"""CPU checks for native views, raw frame alignment and the published table."""

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data import NTUDataLoaders
from evaluate_aclnet_occlusion import align_raw_frames, lookup_raw_poses, read_windows
from evaluate_frame_occlusion import (apply_windows, build_sampling, evaluate, input_views,
                                      mask_windows, native_view_slots)
from evaluate_state_ablation import rebuild_view_tracks
from frame_occlusion_report import write_comparison
from prepare_ntu60_cs import load_sgn_preprocessing, read_sgn_sequence


class FrameOcclusionTest(unittest.TestCase):
    def test_native_clean_views(self):
        x = np.zeros((3, 300, 150), dtype=np.float32)
        x[0, 1:37:2, :75] = 1
        x[0, 9:44:2, 75:] = 2
        x[1, 2:5, 75:] = 3
        x[2, :300, :] = 4
        rng = np.random.RandomState(1337)
        slots = np.array([native_view_slots(row, rng) for row in x])
        self.assertEqual(int((slots[1] == -1).sum()), 85)
        got = input_views(x, slots, np.zeros_like(slots, dtype=bool))

        np.random.seed(1337)
        legacy = NTUDataLoaders.__new__(NTUDataLoaders)
        legacy.dataset, legacy.seg = 'NTU', 20
        expected, labels = legacy.collate_fn_fix_test(list(zip(x, (1, 2, 3))))
        np.testing.assert_array_equal(got.reshape(-1, 20, 75), expected.numpy())
        np.testing.assert_array_equal(labels.numpy(), (1, 2, 3))

    def test_original_timeline_preserves_missing_frames_and_both_actors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = 'S001C001P003R001A050'
            path = root / f'{name}.skeleton'
            lines = ['18']
            raw_players = [[], []]
            for t in range(18):
                actors = [] if t == 2 else ([1] if t == 4 else [0, 1])
                lines.append(str(len(actors)))
                for actor in actors:
                    lines.extend((f'{actor + 1} 0 0 0 0 0 0 0 0 0', '25'))
                    xyz = np.array([(actor + 1 + j * .001, 2 + j * .02, 3 + t * .01) for j in range(25)],
                                   dtype=np.float32)
                    raw_players[actor].append(xyz)
                    lines.extend(' '.join(map(str, p)) + ' 0 0 0 0 0 0 0 0 0' for p in xyz)
            path.write_text('\n'.join(lines) + '\n')
            with TemporaryDirectory() as scratch, load_sgn_preprocessing(Path(scratch)) as preprocessing:
                sequence, frames, track_ids = read_sgn_sequence(root, name, preprocessing, capture_tracks=True)
            self.assertTrue(np.any((frames[:, 0] != frames[:, 1]) & (frames.min(axis=1) >= 0)))
            self.assertFalse(np.any(frames == 2))
            np.testing.assert_array_equal(np.unique(track_ids[frames >= 0]), [0, 1])

            x = np.zeros((1, 300, 150), dtype=np.float32)
            x[0, :len(sequence)] = sequence
            result = build_sampling(x, np.array([49]), np.array([name]), root, 1337, 'test-digest')
            reconstructed = np.empty_like(x)
            rebuild_view_tracks(reconstructed, [name], result, root, include_timeline=True, populate_coordinates=True)
            np.testing.assert_array_equal(reconstructed, x)
            result['observed_raw_frames'][0, 0] = 999
            with self.assertRaisesRegex(ValueError, 'differs from the saved clean timeline'):
                rebuild_view_tracks(reconstructed, [name], result, root, populate_coordinates=True)
            starts, widths = np.array([5]), np.array([8])
            sampled = result['view_raw_frames']
            missing = apply_windows(sampled, starts, widths)
            masked = input_views(x, result['person_slots'], missing)
            clean = input_views(x, result['person_slots'], np.zeros_like(missing))
            self.assertEqual(masked.shape, (1, 5, 20, 75))
            self.assertTrue(missing.any())
            self.assertFalse(masked[missing].any())
            np.testing.assert_array_equal(masked[~missing], clean[~missing])

            poses = lookup_raw_poses(path)
            right = np.array(raw_players[1], dtype=np.float16)[None]
            expected = [t for t in range(18) if t != 2]
            np.testing.assert_array_equal(align_raw_frames(right, poses, name)[0], expected)
            pose = next(iter(poses))
            poses[pose].append(99)
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                align_raw_frames(np.array(raw_players[0][:1], dtype=np.float16)[None], poses, name)

    def test_windows_stable_under_reordering_and_clip_short_samples(self):
        names, lengths = np.array(['sample1', 'sample2', 'sample3']), np.array([7, 80, 150])
        starts, widths = mask_windows(names, lengths, 30, 2026)
        perm = np.array([2, 0, 1])
        reordered, _ = mask_windows(names[perm], lengths[perm], 30, 2026)
        np.testing.assert_array_equal(reordered, starts[perm])
        np.testing.assert_array_equal(widths, (7, 30, 30))
        self.assertTrue(np.all(starts + widths <= np.minimum(lengths, 100)))
        self.assertEqual(mask_windows(names, lengths, 0, 0)[1].sum(), 0)

    def test_paper_table_has_correct_mean_and_pending_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_comparison(root)
            with (root / 'comparison.csv').open(encoding='utf-8', newline='') as stream:
                by_model = {row['方法']: row for row in csv.DictReader(stream)}
            self.assertEqual(by_model['SkeleFormer (Input Fusion)']['遮挡均值'], '61.52')
            self.assertEqual(by_model['SkeleFormer (JMSF)']['遮挡均值'], '65.60')
            self.assertEqual(by_model['GCN-Mamba']['0 帧'], '待测')

    def test_six_conditions_export_reusable_windows_and_predictions(self):
        class ScoreFixture(torch.nn.Module):
            def __init__(self, *args):
                super().__init__()

            def forward(self, clips):
                output = clips.new_zeros((len(clips), 60))
                output[:, 0] = clips.sum((1, 2))
                return output

        x = np.zeros((2, 300, 150), dtype=np.float32)
        x[:, :51, :75] = 1
        y = np.array([0, 1])
        rng = np.random.RandomState(1337)
        slots = np.array([native_view_slots(row, rng) for row in x])
        sampling = dict(sample_ids=np.array(['clip_a', 'clip_b']), observed_raw_frames=np.tile(np.arange(51), (2, 1)),
                        view_raw_frames=slots // 2, person_slots=slots, data_sha256='fixture')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / 'weights.pth'
            checkpoint.touch()
            args = SimpleNamespace(output=root, checkpoint=checkpoint, data_path=root / 'data.npz', batch_size=1,
                                   mask_seeds=[2026], sampling_seed=1337)
            with patch.dict(sys.modules, {'model_Mamba': SimpleNamespace(GCN_Mamba=ScoreFixture)}), \
                 patch.object(torch.nn.Module, 'cuda', lambda value: value), \
                 patch.object(torch.Tensor, 'cuda', lambda value: value), \
                 patch('torch.cuda.get_device_name', return_value='CPU fixture'), \
                 patch('importlib.metadata.version', return_value='fixture'), \
                 patch('evaluate_frame_occlusion.load_model_weights'):
                evaluate(args, x, y, sampling)
            windows, seeds = read_windows(root / 'mask_manifest.csv')
            self.assertEqual(seeds, [2026])
            self.assertEqual(len(windows), 6)
            with (root / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 12)


if __name__ == '__main__':
    unittest.main()
