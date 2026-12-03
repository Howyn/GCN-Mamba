"""CPU regressions for held-out subjects, masked origins, and paired statistics."""

import csv
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from audit_ntu60_train_ids import audit
from data import NTUDataLoaders, load_ntu60_cs_npz
from evaluate_frame_occlusion import sha256
from evaluate_state_ablation import load_shared_sampling
from frame_occlusion_report import FRAME_COUNTS
from report_formal_ntu60 import METHODS, audit_rows, clustered_ci, report, write_gate_confirmation
from state_ablation import recenter_visible_poses


class FormalNTU60Test(unittest.TestCase):
    def test_confirmation_uses_separate_window_seeds_and_requires_the_same_checkpoint(self):
        names = ['S001C001P003R001A001', 'S001C001P006R001A001']
        subjects = np.array([3, 6])
        shared = dict(data_sha256='data', sampling_sha256='sampling', checkpoint_sha256='weight',
                      checkpoint_provenance={'training_seed': 1337}, views=5, frames_per_view=20,
                      interpolation_write_strength=0.5, normalization='visible_origin', independent_validation=True)
        previous, current = dict(shared, mask_seeds=[2026]), dict(shared, mask_seeds=[2027, 2028])
        old_keys = [(0, 0)] + [(2026, frame) for frame in FRAME_COUNTS[1:]]
        keys = [(0, 0)] + [(seed, frame) for seed in current['mask_seeds'] for frame in FRAME_COUNTS[1:]]
        old_values = np.zeros((len(old_keys), 3, len(names)), dtype=np.int8)
        values = np.zeros((len(keys), 3, len(names)), dtype=np.int8)
        old_values[1:, 2, 0] = 1
        values[6:, 1, :] = 1
        with (TemporaryDirectory() as tmp,
              patch('report_formal_ntu60.read_run', return_value=(previous, old_keys, old_values, None))):
            out = Path(tmp)
            write_gate_confirmation(out, out, names, subjects, current, keys, values, draws=1000)
            with (out / 'gate_confirmation.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(row['mask_seed'], float(row['long_gap_gain_pp'])) for row in rows],
                             [('2026', 50.), ('2027', 0.), ('2028', -100.)])
            changed = dict(current, checkpoint_sha256='other')
            with self.assertRaisesRegex(ValueError, 'identical weights'):
                write_gate_confirmation(out, out, names, subjects, changed, keys, values, draws=1000)

    def test_shared_sampling_reuses_historical_windows_for_a_new_checkpoint(self):
        names = np.array(['S001C001P003R001A001'])
        labels = np.array([0])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference, output = root / 'reference', root / 'output'
            reference.mkdir()
            output.mkdir()
            data_path, checkpoint = root / 'test.npz', root / 'new.pth'
            data_path.write_bytes(b'test data')
            checkpoint.write_bytes(b'new weights')
            digest = sha256(data_path)
            slots = np.zeros((1, 5, 20), dtype=np.int16)
            np.savez(reference / 'sampling.npz', data_sha256=digest, sampling_seed=1337, sample_ids=names,
                     labels=labels, observed_raw_frames=np.array([[99]]), person_slots=slots, view_raw_frames=slots)
            manifest = reference / 'mask_manifest.csv'
            with manifest.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(('sample_id', 'label', 'seed', 'nominal_frames', 'raw_length', 'start_raw_0based',
                                 'actual_frames'))
                writer.writerows((names[0], 0, 2026 if frames else 0, frames, 100, 3 if frames else 0, frames)
                                 for frames in FRAME_COUNTS)
            summary = dict(full_xsub=True, views=5, frames_per_view=20, data_sha256=digest, sampling_seed=1337,
                           mask_manifest_sha256=sha256(manifest), checkpoint_sha256='historical checkpoint')
            (reference / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            args = SimpleNamespace(shared_sampling=reference, data_path=data_path, checkpoint=checkpoint,
                                   output=output, limit=None, mask_seeds=[2026, 2027, 2028])
            _, _, _, windows, baseline, hashes = load_shared_sampling(args, names, labels)
            args.data_path = None
            _, _, sampling, raw_windows, _, raw_hashes = load_shared_sampling(args, names, labels)
            np.testing.assert_array_equal(raw_windows[2026, 50][0], windows[2026, 50][0])
            np.testing.assert_array_equal(sampling['observed_raw_frames'], [[99]])
            self.assertEqual(raw_hashes['data_sha256'], digest)
        self.assertEqual(len(windows), 16)
        self.assertEqual(windows[2026, 50][0].tolist(), [3])
        self.assertIsNone(baseline)
        self.assertNotEqual(hashes['checkpoint_sha256'], summary['checkpoint_sha256'])

    def test_subject_validation_loads_only_the_named_training_split(self):
        names = np.array([f'S001C001P{subject:03}R001A{label + 1:03}'
                          for subject in (1, 9) for label in range(60)])
        y = np.tile(np.arange(60), 2)
        x = np.arange(len(y))[:, None, None]
        with patch('data.load_ntu60_cs_npz', return_value=(x, y, names)) as load:
            loader = NTUDataLoaders('NTU', 0, data_path='named.npz', subject_validation=True)
        load.assert_called_once_with('named.npz', splits=('train',), include_names=True, train_id_manifest=None)
        np.testing.assert_array_equal(loader.train_names, names[:60])
        np.testing.assert_array_equal(loader.val_names, names[60:])
        self.assertFalse(hasattr(loader, 'test_set'))
        self.assertIs(loader.train_set.dataset, loader.val_set.dataset)
        self.assertEqual(int(loader.val_set[0][0].item()), 60)
        with (patch('prepare_ntu60_cs.load_raw_training_split', return_value=(x, y, names)) as raw,
              patch('data.load_ntu60_cs_npz') as npz):
            raw_loader = NTUDataLoaders('NTU', 0, subject_validation=True, raw_train_dir='raw')
        raw.assert_called_once_with('raw')
        npz.assert_not_called()
        np.testing.assert_array_equal(raw_loader.val_names, loader.val_names)

    def test_verified_train_ids_reuse_source_without_a_coordinate_copy(self):
        names = ['S001C001P001R001A001', 'S001C001P009R001A002']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'skes_available_name.txt').write_text('\n'.join(names), encoding='utf-8')
            (root / 'performer.txt').write_text('1\n9\n', encoding='utf-8')
            (root / 'label.txt').write_text('1\n2\n', encoding='utf-8')
            (root / 'samples_with_missing_skeletons.txt').write_text('', encoding='utf-8')
            source, index = root / 'data.npz', root / 'ids.npz'
            x = np.ones((2, 300, 150), dtype=np.float32)
            y = np.eye(60, dtype=np.uint8)[[0, 1]]
            np.savez(source, x_train=x, y_train=y)
            with (patch('data.NTU60_STATS', root), patch('audit_ntu60_train_ids.NTU60_STATS', root),
                  patch('audit_ntu60_train_ids.load_sgn_preprocessing', return_value=nullcontext(None)),
                  patch('audit_ntu60_train_ids.verified_sgn_sequence') as verify):
                audit(source, root, index)
                self.assertEqual([call.args[1] for call in verify.call_args_list], names)
                self.assertLess(index.stat().st_size, 4096)
                _, _, ids = load_ntu60_cs_npz(source, splits=('train',), include_names=True,
                                              train_id_manifest=index)
                self.assertEqual(ids.tolist(), names)
                x[0, 0, 0] = 2
                np.savez(source, x_train=x, y_train=y)
                with self.assertRaisesRegex(ValueError, 'different coordinate or label export'):
                    load_ntu60_cs_npz(source, splits=('train',), include_names=True, train_id_manifest=index)

    def test_recenter_uses_visible_coordinates_and_cancels_the_old_origin(self):
        # Actor 1 at synthetic frame 0 is masked. A visible actor-2 pose is earlier
        # than the first visible actor-1 pose, which still has priority as the anchor.
        frames = np.array([[0, 2, 4, 4, 7, -1]])
        masked_origin = np.array([0])
        poses = np.broadcast_to(np.array([99, 12, 20, 24, 32, 0], dtype=np.float32)[:, None, None],
                                (6, 25, 3)).copy()
        x = poses.reshape(1, 3, 150)
        result = recenter_visible_poses(x, frames, masked_origin, np.array([0]), np.array([2]))
        np.testing.assert_array_equal(result.reshape(6, 75)[:, 0], [0, -8, 0, 4, 12, 0])
        moved = poses.copy()
        moved[frames[0] >= 0] += 17
        moved[0] = -80
        changed = recenter_visible_poses(moved.reshape(x.shape), frames, masked_origin, np.array([0]), np.array([2]))
        np.testing.assert_array_equal(changed, result)
        self.assertIs(recenter_visible_poses(x, frames, masked_origin, np.array([2]), np.array([2])), x)
        empty = recenter_visible_poses(x, frames, masked_origin, np.array([0]), np.array([10]))
        self.assertFalse(np.any(empty))

    def test_cluster_bootstrap_keeps_all_videos_in_the_selected_participants(self):
        effects = np.array([1., 1., -1.])
        subjects = np.array([1, 1, 2])
        self.assertEqual(clustered_ci(effects, subjects, np.random.default_rng(1337), 5000), [-100., 100.])

    def test_audit_groups_changes_by_reference_visibility(self):
        before = np.array([[[0, 1], [0, 1], [1, 1]]], dtype=np.int8)
        after = np.array([[[1, 1], [1, 1], [1, 1]]], dtype=np.int8)
        covered = np.array([[True, False]])
        rows = audit_rows(before, after, covered, [(2026, 30)])
        subgroup = next(row for row in rows if row['group'] == 'original_origin_occluded' and row['method'] == 'A')
        self.assertEqual((subgroup['samples'], subgroup['change_pp']), (1, 100.))
        after[0, 0, 1] = 0
        with self.assertRaisesRegex(ValueError, 'visible original reference'):
            audit_rows(before, after, covered, [(2026, 30)])

    def test_report_separates_training_and_window_seed_effects(self):
        names = ['S001C001P003R001A001', 'S001C001P006R001A001']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'skes_available_name.txt').write_text('\n'.join(names), encoding='utf-8')
            runs = []
            for training_seed in (1337, 1338):
                directory = root / str(training_seed)
                directory.mkdir()
                runs.append(directory)
                summary = dict(full_xsub=True, samples=2, mask_seeds=[2026, 2027], data_sha256='data',
                               sampling_sha256='sampling', mask_manifest_sha256='masks', views=5, frames_per_view=20,
                               interpolation_write_strength=0.5, normalization='visible_origin',
                               independent_validation=True, checkpoint_provenance=dict(training_seed=training_seed))
                (directory / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
                with (directory / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('method', 'sample_id', 'label', 'seed', 'frames', 'prediction', 'correct',
                                     'original_origin_occluded'))
                    keys = [(0, 0)] + [(seed, n) for seed in summary['mask_seeds'] for n in FRAME_COUNTS[1:]]
                    for seed, frames in keys:
                        for name in names:
                            for method in METHODS:
                                correct = int(not frames or (method == METHODS[-1] and seed == 2026
                                                             and training_seed == 1337))
                                writer.writerow((method, name, 0, seed, frames, 1-correct, correct, 0))
            out = root / 'output'
            with patch('data.NTU60_STATS', root):
                report(runs, out, draws=1000)
            result = json.loads((out / 'paired_summary.json').read_text(encoding='utf-8'))['long_gap']
        self.assertEqual(result['gain_pp'], 25.0)
        self.assertEqual(result['training_seed_gains_pp'], {'1337': 50., '1338': 0.})
        self.assertEqual(result['mask_seed_gains_pp'], {'2026': 50., '2027': 0.})


if __name__ == '__main__':
    unittest.main()
