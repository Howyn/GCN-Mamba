"""CPU regression tests for elapsed time, motion repair, and selective state masking."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluate_state_ablation import joint_major
from state_ablation import ScanInputs, cadence_and_elapsed, masked_scan, repaired_velocity


class StateAblationTest(unittest.TestCase):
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
