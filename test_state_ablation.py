"""CPU regression tests for elapsed time, motion repair, and selective state masking."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from calibrate_paper_ntu60 import PAIR_GRID, gate_key, select_coefficients
from evaluate_state_ablation import PROFILES, export_results, joint_major, score_batch
from evaluate_frame_occlusion import input_views
from frame_occlusion_report import FRAME_COUNTS
from state_ablation import (ScanInputs, cadence_and_elapsed, gated_write_scan, interpolated_views, masked_scan,
                            interpolate_targets, repaired_velocity, sampled_interpolated_views, source_gated_write_scan)


class StateAblationTest(unittest.TestCase):
    def test_nearest_and_linear_share_endpoint_sources(self):
        frames = np.array([0, 2, 4, 6, 4, 1, 4])
        tracks = np.array([0, 0, 0, 0, 1, 1, 2])
        poses = np.array([[2], [999], [999], [8], [999], [4], [999]], dtype=np.float32)
        targets = np.array([1, 2, 4, 6])
        linear, linear_source = interpolate_targets(poses, frames, tracks, targets, 2, 3)
        nearest, nearest_source = interpolate_targets(poses, frames, tracks, targets, 2, 3, nearest=True)
        np.testing.assert_array_equal(linear.ravel(), [4, 6, 4, 0])
        np.testing.assert_array_equal(nearest.ravel(), [2, 8, 4, 0])
        np.testing.assert_array_equal(linear_source, [2, 2, 1, 0])
        np.testing.assert_array_equal(nearest_source, linear_source)

    def test_source_gate_and_selection_keep_ungated_positions_and_prefer_global_ties(self):
        inputs = ScanInputs(*(torch.ones(1, 1, 3) * k for k in range(1, 6)))
        with patch('state_ablation.run_scan') as scan:
            source_gated_write_scan(None, inputs, torch.tensor([[0, 1, 2]]), torch.tensor([1., 0.25, 0.5]))
        _, current, delta, write, read, gate = scan.call_args.args
        torch.testing.assert_close(write.flatten(), torch.tensor([3., .75, 1.5]))
        self.assertIs(delta, inputs.delta)
        self.assertIs(read, inputs.read)
        validation = {gate_key(pair): np.zeros(3, dtype=bool) for pair in PAIR_GRID}
        best, _, picked = select_coefficients(validation)
        self.assertEqual((best, picked), ((.5, .5), 'best_global_gate'))
        validation[gate_key((.25, .75))][0] = True
        best, source, picked = select_coefficients(validation)
        self.assertEqual((source, picked), ((.25, .75), 'source_gate'))

    def test_interpolation_uses_unsampled_same_track_anchors_and_ignores_hidden_poses(self):
        frames = np.array([[0, -1, 2, 2, 5, 5, 8, 8, 11, -1, -1, -1]])
        tracks = np.array([[0, -1, 0, 1, 0, 2, 0, 1, 0, -1, -1, -1]])
        poses = np.array([4, 0, 900, 900, 900, 900, 20, 80, 28, 0, 0, 0], dtype=np.float32)
        x = np.repeat(poses, 75).reshape(1, 6, 150)
        slots = np.array([[[4, 2, 3, 5, 8, -1], [2, 4, 5, 3, 8, -1]]])
        missing = (slots >= 2) & (slots <= 5)
        views = input_views(x, slots, missing)
        repaired, filled = interpolated_views(views, x, slots, missing, frames, tracks, np.array([2]), np.array([6]))
        np.testing.assert_array_equal(repaired[..., 0], [[[14, 8, 80, 0, 28, 0], [8, 14, 0, 80, 28, 0]]])
        np.testing.assert_array_equal(filled, [[[1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0]]])
        x.reshape(-1, 75)[2:6] = -1234
        changed, _ = interpolated_views(views, x, slots, missing, frames, tracks, np.array([2]), np.array([6]))
        np.testing.assert_array_equal(changed, repaired)
        np.testing.assert_array_equal(
            interpolated_views(views, x, slots, np.zeros_like(missing), frames, tracks, np.array([0]), np.array([0]))[0],
            views)

    def test_sampled_interpolation_cannot_share_anchors_between_views(self):
        frames = np.array([[[0, 4, -1], [-1, 4, 8], [0, 4, 8]]])
        tracks = np.where(frames >= 0, 0, -1)
        poses = np.array([[[10, 0, 0], [0, 0, 30], [10, 0, 30]]], dtype=np.float32)[..., None]
        actual = sampled_interpolated_views(poses, frames, tracks, frames == 4, np.array([2]), np.array([4]))
        np.testing.assert_array_equal(actual[..., 0], [[[10, 10, 0], [0, 30, 30], [10, 20, 30]]])

    def test_gate_changes_only_state_write_at_filled_tokens(self):
        inputs = ScanInputs(*(torch.arange(1, 5, dtype=torch.float32).reshape(1, 1, 4) * k for k in range(1, 6)))
        filled = torch.tensor([[False, True, False, True]])
        with patch('state_ablation.run_scan') as scan:
            gated_write_scan(None, inputs, filled, 0.5)
        _, current, delta, write, read, gate = scan.call_args.args
        for actual, original in ((current, inputs.current), (delta, inputs.delta), (read, inputs.read),
                                 (gate, inputs.gate)):
            self.assertIs(actual, original)
        torch.testing.assert_close(write.flatten(), torch.tensor([3., 3., 9., 6.]))

    def test_freeze_motion_combines_repaired_tokens_with_zero_decay(self):
        model = SimpleNamespace(mamba=None)
        batch = np.zeros((1, 5, 20, 75), dtype=np.float32)
        times = np.broadcast_to(np.arange(20), (1, 5, 20))
        methods = PROFILES['freeze-motion']
        model.encode_tokens = lambda inputs, velocity=None: ('native' if velocity is None else 'repaired', None)
        with (patch.object(torch.Tensor, 'cuda', lambda value: value),
              patch('evaluate_state_ablation.prepare_scan', side_effect=lambda mamba, tokens: tokens),
              patch('evaluate_state_ablation.views_to_logits', return_value=0),
              patch('evaluate_state_ablation.intervention_logits', side_effect=lambda *args: (args[2], args[-1]))):
            scores, _ = score_batch(model, batch, times, np.zeros_like(times), times == 2, np.array([2]),
                                    methods, 0.05)
        self.assertEqual(set(scores), set(methods))
        self.assertEqual(scores['A_freeze'], ('native', 0.))
        self.assertEqual(scores['A_freeze_velocity'], ('repaired', 0.))

    def test_report_keeps_confirmation_seeds_separate_and_shares_clean(self):
        args = SimpleNamespace(mask_seeds=[2027, 2028], profile='freeze-motion', reference='reference')
        conditions = [(0, 0)] + [(seed, frames) for seed in args.mask_seeds for frames in FRAME_COUNTS[1:]]
        rows = [dict(seed=seed, frames=frames, method=method,
                     top1=90. if frames == 0 else 50. + (seed - 2027) * offset)
                for seed, frames in conditions for offset, method in enumerate(PROFILES[args.profile])]
        with TemporaryDirectory() as temp:
            out = Path(temp)
            export_results(out, rows, {}, args, 4, 0.)
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        combined = [row for row in summary['table'] if row['method'] == 'A_freeze_velocity']
        self.assertEqual([(row['mask_seed'], row['top1_0'], row['long_gap_gain_pp']) for row in combined],
                         [(2027, 90., 0.), (2028, 90., 3.)])

    def test_elapsed_counts_duplicate_person_frames_once(self):
        frames = np.array([[[1, 5, 7, 5, 9, 13]]])
        missing = (frames >= 4) & (frames < 10)
        _, elapsed = cadence_and_elapsed(frames, missing, np.array([4]))
        np.testing.assert_array_equal(elapsed[0, 0], (0, 2, 2, 0, 2, 0))

    def test_recovery_uses_observed_same_track_and_raw_time(self):
        frames = np.array([[[0, 1, 3, 4, 5, 6]]])
        tracks = np.array([[[0, 1, 0, 1, 0, 1]]])
        missing = np.array([[[False, False, True, True, False, False]]])
        clips = np.array([[[[1], [100], [0], [0], [11], [110]]]], dtype=np.float32)
        result = repaired_velocity(clips, frames, tracks, missing, np.ones((1, 1)))
        np.testing.assert_array_equal(result.flatten(), [0, 99, 0, 0, 2, 2])
        with_no_reliable_history = tracks.copy()
        with_no_reliable_history[..., 5] = 2
        result = repaired_velocity(clips, frames, with_no_reliable_history, missing, np.ones((1, 1)))
        self.assertEqual(result[0, 0, 5, 0], 0)

    def test_clean_velocity_follows_original_difference(self):
        clips = np.random.default_rng(1337).standard_normal((2, 5, 20, 75)).astype(np.float32)
        frames = np.tile(np.arange(20), (2, 5, 1))
        tracks = np.tile(np.arange(20) % 2, (2, 5, 1))
        actual = repaired_velocity(clips, frames, tracks, np.zeros_like(frames, dtype=bool), np.ones((2, 5)))
        expected = np.zeros_like(clips)
        expected[:, :, 1:] = clips[:, :, 1:] - clips[:, :, :-1]
        np.testing.assert_array_equal(actual, expected)

    def test_mask_matches_joint_major_scan(self):
        m = np.zeros((1, 5, 20), dtype=bool)
        m[0, 0, 7] = True
        with patch.object(torch.Tensor, 'cuda', lambda value: value):
            expanded = joint_major(m)
        self.assertEqual(tuple(expanded.shape), (5, 500))
        self.assertEqual(expanded[0].nonzero().ravel().tolist(), list(range(7, 500, 20)))
        self.assertEqual(expanded[1:].count_nonzero().item(), 0)

    def test_freeze_and_decay_both_disable_writes_during_gap(self):
        def scan(current, delta, a, write, read, **kwargs):
            self.assertFalse(kwargs['delta_softplus'])
            h = torch.zeros_like(current[:, :, 0])
            outputs = []
            for i in range(current.shape[-1]):
                h = h * (delta[:, :, i] * a[0, 0]).exp() + delta[:, :, i] * write[:, :, i] * current[:, :, i]
                outputs.append(h)
            return torch.stack(outputs, dim=-1)

        kernel = ModuleType('mamba_ssm.ops.selective_scan_interface')
        kernel.selective_scan_fn = scan
        mamba = SimpleNamespace(dt_proj=SimpleNamespace(bias=torch.zeros(1)), A_log=torch.zeros(1, 1),
                                D=torch.zeros(1), out_proj=torch.nn.Identity())
        one = torch.ones(1, 1, 4)
        inputs = ScanInputs(torch.tensor([[[1., 100., 200., 1.]]]), one, one, one, one)
        mask = torch.tensor([[False, True, True, False]])
        elapsed = torch.tensor([[0., 3., 2., 0.]])
        with patch.dict(sys.modules, {kernel.__name__: kernel}):
            frozen = masked_scan(mamba, inputs, mask, elapsed, 0.).flatten()
            decayed = masked_scan(mamba, inputs, mask, elapsed, 0.05).flatten()
        torch.testing.assert_close(frozen[:3], torch.ones(3))
        torch.testing.assert_close(decayed[:3], torch.exp(-torch.log(torch.tensor(2.)) * 0.05 * torch.tensor([0, 3, 5])))
        self.assertLess(decayed[3], frozen[3])


if __name__ == '__main__':
    unittest.main()
