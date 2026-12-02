"""Inference-only changes to the GCN-Mamba velocity and Mamba-1 recurrence."""

from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F


def cadence_and_elapsed(frame_ids, missing, starts):
    """Return per-view nominal cadence and elapsed raw time charged once per visited frame."""
    elapsed = np.zeros(frame_ids.shape, dtype=np.float32)
    cadence = np.ones(frame_ids.shape[:2], dtype=np.float32)
    for i, views in enumerate(frame_ids):
        for j, times in enumerate(views):
            observed = np.unique(times[times >= 0])
            if len(observed) > 1:
                cadence[i, j] = np.median(np.diff(observed))
            slots = np.flatnonzero(missing[i, j])
            if slots.size:
                hits, first = np.unique(times[slots], return_index=True)
                increments = np.diff(hits.astype(int), prepend=int(starts[i]) - 1)
                elapsed[i, j, slots[first]] = increments
    return cadence, elapsed


def repaired_velocity(batch, frame_ids, tracks, missing, cadence):
    """Repair only difference terms touched by the gap, using same-track observed poses."""
    velocity = np.zeros_like(batch)
    velocity[:, :, 1:] = batch[:, :, 1:] - batch[:, :, :-1]
    velocity[missing] = 0

    indexes = np.arange(frame_ids.shape[-1])
    earlier = ((indexes[:, None] > indexes[None, :])
               & (frame_ids[..., :, None] > frame_ids[..., None, :])
               & (tracks[..., :, None] == tracks[..., None, :])
               & (tracks[..., :, None] >= 0))
    prior = np.where(earlier, indexes, -1).max(axis=-1)
    prior_missing = np.take_along_axis(missing, np.maximum(prior, 0), axis=-1) & (prior >= 0)
    adjacent_missing = np.zeros_like(missing)
    adjacent_missing[:, :, 1:] = missing[:, :, :-1]
    new_track_after_gap = (prior < 0) & (np.cumsum(missing, axis=-1) > 0)
    boundary = ~missing & (tracks >= 0) & (prior_missing | adjacent_missing | new_track_after_gap)
    velocity[boundary] = 0
    previous = np.where(earlier & ~missing[..., None, :], indexes, -1).max(axis=-1)
    i, j, k = np.nonzero(boundary & (previous >= 0))
    prev = previous[i, j, k]
    elapsed = frame_ids[i, j, k] - frame_ids[i, j, prev]
    scale = np.minimum(1., cadence[i, j] / elapsed)
    velocity[i, j, k] = (batch[i, j, k] - batch[i, j, prev]) * scale[:, None]
    return velocity


class ScanInputs(NamedTuple):
    current: torch.Tensor
    delta: torch.Tensor
    write: torch.Tensor
    read: torch.Tensor
    gate: torch.Tensor


def prepare_scan(mamba, tokens):
    from causal_conv1d import causal_conv1d_fn

    batch, length, channels = tokens.shape
    projected = mamba.in_proj.weight @ tokens.reshape(-1, channels).t()
    projected = projected.reshape(-1, batch, length).permute(1, 0, 2)
    if mamba.in_proj.bias is not None:
        projected = projected + mamba.in_proj.bias[None, :, None]
    source, gate = projected.chunk(2, dim=1)
    current = causal_conv1d_fn(source.contiguous(), mamba.conv1d.weight[:, 0, :],
                              mamba.conv1d.bias, activation=mamba.activation)
    step, write, read = mamba.x_proj(current.transpose(1, 2)).split(
        (mamba.dt_rank, mamba.d_state, mamba.d_state), dim=-1)
    step = F.linear(step, mamba.dt_proj.weight, mamba.dt_proj.bias).transpose(1, 2)
    return ScanInputs(current, F.softplus(step), write.transpose(1, 2), read.transpose(1, 2), gate)


def masked_scan(mamba, inputs, missing, elapsed, decay):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    current, delta, write, read, gate = inputs
    missing = missing[:, None, :]
    gap_delta = decay * elapsed[:, None, :] * F.softplus(mamba.dt_proj.bias.float())[None, :, None]
    delta = torch.where(missing, gap_delta, delta)
    write = write.masked_fill(missing, 0)
    output = selective_scan_fn(current.contiguous(), delta.contiguous(), -mamba.A_log.float().exp(),
                               write.contiguous(), read.contiguous(), D=mamba.D.float(), z=gate.contiguous(),
                               delta_softplus=False)
    return mamba.out_proj(output.transpose(1, 2))
