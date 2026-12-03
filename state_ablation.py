"""Inference-only input repair and changes to the GCN-Mamba Mamba-1 recurrence."""

from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F


def recenter_visible_poses(sequences, raw_frames, origin_frames, starts, widths):
    """Remove the shared SGN translation from an occluded reference using a visible joint."""
    affected = (origin_frames >= starts) & (origin_frames < starts + widths)
    if not affected.any():
        return sequences
    recentered = sequences.copy()
    for i in np.flatnonzero(affected):
        frames = raw_frames[i]
        visible = (frames >= 0) & ((frames < starts[i]) | (frames >= starts[i] + widths[i]))
        candidates = np.flatnonzero(visible)
        source = sequences[i].reshape(-1, 25, 3)
        target = recentered[i].reshape(-1, 25, 3)
        target.fill(0.)
        if candidates.size:
            first_actor = candidates[candidates % 2 == 0]
            anchors = first_actor if first_actor.size else candidates
            anchor = anchors[frames[anchors].argmin()]
            target[candidates] = source[candidates] - source[anchor, 1]
    return recentered


def interpolate_targets(poses, frames, tracks, targets, start, width, nearest=False):
    values = np.zeros_like(poses[targets])
    anchor_counts = np.zeros(len(targets), dtype=np.uint8)
    target_tracks = tracks[targets]
    for track in np.unique(target_tracks[target_tracks >= 0]):
        same_track = (tracks == track) & (frames >= 0)
        before = np.flatnonzero(same_track & (frames < start))
        after = np.flatnonzero(same_track & (frames >= start + width))
        before = before[np.any(poses[before], axis=1)]
        after = after[np.any(poses[after], axis=1)]
        selected = target_tracks == track
        if before.size and after.size:
            left = before[frames[before].argmax()]
            right = after[frames[after].argmin()]
            weights = (frames[targets[selected]] - frames[left]) / (frames[right] - frames[left])
            values[selected] = (poses[np.where(weights <= 0.5, left, right)] if nearest
                                else poses[left] + weights[:, None] * (poses[right] - poses[left]))
            anchor_counts[selected] = 2
        elif before.size or after.size:
            anchor = before[frames[before].argmax()] if before.size else after[frames[after].argmin()]
            values[selected] = poses[anchor]
            anchor_counts[selected] = 1
    return values, anchor_counts


def interpolated_views(batch, sequences, slots, missing, raw_frames, track_ids, starts, widths, *, nearest=False,
                       distinguish_sources=False):
    """Interpolate sampled targets using all visible observations on the original timeline."""
    repaired = batch.copy()
    anchor_counts = np.zeros(missing.shape, dtype=np.uint8)
    for i in np.flatnonzero(missing.any(axis=(1, 2))):
        views, steps = np.nonzero(missing[i])
        targets = slots[i, views, steps]
        poses = sequences[i].reshape(-1, 75)
        repaired[i, views, steps], anchor_counts[i, views, steps] = interpolate_targets(
            poses, raw_frames[i], track_ids[i], targets, starts[i], widths[i], nearest=nearest)
    return repaired, anchor_counts if distinguish_sources else anchor_counts != 0


def sampled_interpolated_views(batch, frames, tracks, missing, starts, widths):
    """Use only the visible tokens within each individual test view."""
    repaired = batch.copy()
    for i, view in zip(*np.nonzero(missing.any(axis=2))):
        targets = np.flatnonzero(missing[i, view])
        repaired[i, view, targets], _ = interpolate_targets(batch[i, view], frames[i, view], tracks[i, view],
                                                            targets, starts[i], widths[i])
    return repaired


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
    current, delta, write, read, gate = inputs
    missing = missing[:, None, :]
    gap_delta = decay * elapsed[:, None, :] * F.softplus(mamba.dt_proj.bias.float())[None, :, None]
    delta = torch.where(missing, gap_delta, delta)
    write = write.masked_fill(missing, 0)
    return run_scan(mamba, current, delta, write, read, gate)


def gated_write_scan(mamba, inputs, filled, strength):
    """Scale the input write at interpolated tokens, preserving the transition and readout."""
    current, delta, write, read, gate = inputs
    write = torch.where(filled[:, None, :], strength * write, write)
    return run_scan(mamba, current, delta, write, read, gate)


def source_gated_write_scan(mamba, inputs, anchor_counts, coefficients):
    """Select weights for unfilled, single-anchor and double-anchor inputs respectively."""
    current, delta, write, read, gate = inputs
    strengths = coefficients[anchor_counts.long()]
    return run_scan(mamba, current, delta, write * strengths[:, None, :], read, gate)


def run_scan(mamba, current, delta, write, read, gate):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    output = selective_scan_fn(current.contiguous(), delta.contiguous(), -mamba.A_log.float().exp(),
                               write.contiguous(), read.contiguous(), D=mamba.D.float(), z=gate.contiguous(),
                               delta_softplus=False)
    return mamba.out_proj(output.transpose(1, 2))
