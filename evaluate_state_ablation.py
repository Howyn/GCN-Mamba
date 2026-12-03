"""Run paired GCN-Mamba inference ablations on an audited raw-frame manifest."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from data import (NTU60_STATS, NTU60_TRAIN_SUBJECTS, NTU60_VAL_SUBJECTS, load_ntu60_cs_npz,
                  skeleton_split_sha256)
from evaluate_aclnet_occlusion import read_windows
from evaluate_frame_occlusion import (N_TEST, SEG, VIEWS, apply_windows, input_views, mask_windows, sha256,
                                      test_names, verified_sgn_sequence)
from frame_occlusion_report import FRAME_COUNTS, write_csv
from main_Mamba import load_model_weights
from prepare_ntu60_cs import fill_skeleton_row, load_sgn_preprocessing, read_sgn_sequence
from state_ablation import (cadence_and_elapsed, gated_write_scan, interpolated_views, masked_scan, prepare_scan,
                            recenter_visible_poses, repaired_velocity, sampled_interpolated_views)


PROFILES = {
    'original': ('A', 'A_freeze', 'A_state', 'A_velocity', 'A_state_velocity'),
    'freeze-motion': ('A', 'A_freeze', 'A_velocity', 'A_freeze_velocity'),
    'interpolation': ('A', 'A_interpolation', 'A_freeze_velocity'),
    'interpolation-gate': ('A', 'A_interpolation_sampled', 'A_interpolation', 'A_interpolation_gated'),
}
INTERPOLATION_WRITE_STRENGTH = 0.5


def load_reference_predictions(path, names, labels, conditions):
    indices = {name: i for i, name in enumerate(names)}
    reference = {condition: np.full(len(names), -1, dtype=np.int16) for condition in conditions}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            condition = int(row['seed']), int(row['nominal_frames'])
            index = indices.get(row['sample_id'])
            if condition not in reference or index is None:
                continue
            predicted = int(row['prediction'])
            if reference[condition][index] >= 0 or int(row['label']) != labels[index] or not 0 <= predicted < 60:
                raise ValueError(f'Invalid reference prediction for {row["sample_id"]} in {condition}')
            reference[condition][index] = predicted
    if any((values < 0).any() for values in reference.values()):
        raise ValueError('Reference predictions do not cover all requested samples and conditions')
    return reference


def load_protocol(args, names, labels):
    directory = args.reference
    manifest = directory / 'mask_manifest.csv'
    previous = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    identities = {'data_sha256': sha256(args.data_path), 'checkpoint_sha256': sha256(args.checkpoint),
                  'mask_manifest_sha256': sha256(manifest)}
    if (not previous.get('full_xsub') or previous.get('views') != VIEWS or previous.get('frames_per_view') != SEG
            or any(previous.get(key) != digest for key, digest in identities.items())):
        raise ValueError('Data, checkpoint, or mask manifest differs from the completed baseline run')
    with np.load(directory / 'sampling.npz', allow_pickle=False) as archive:
        sampling = dict(archive)
    if (str(sampling['data_sha256']) != identities['data_sha256']
            or int(sampling['sampling_seed']) != previous.get('sampling_seed')
            or not np.array_equal(sampling['sample_ids'], names) or not np.array_equal(sampling['labels'], labels)
            or any(sampling[key].shape != (len(names), VIEWS, SEG) for key in ('person_slots', 'view_raw_frames'))):
        raise ValueError('Sampling archive does not match the baseline test data')
    windows, seeds = read_windows(manifest)
    if not set(args.mask_seeds).issubset(seeds) or set(windows[0, 0]) != set(names):
        raise ValueError('The baseline manifest has different sample IDs or is missing a requested seed')
    conditions = [(0, 0)] + [(seed, n) for seed in args.mask_seeds for n in FRAME_COUNTS[1:]]

    limit = args.limit or len(names)
    names, labels = names[:limit], labels[:limit]
    selected = {k: sampling[k][:limit] for k in ('person_slots', 'view_raw_frames')}
    by_condition = {}
    for condition in conditions:
        values = np.array([windows[condition][name] for name in names])
        if not np.array_equal(values[:, 0], labels):
            raise ValueError('Mask manifest label mismatch')
        by_condition[condition] = values[:, 1], values[:, 2]
    predictions = load_reference_predictions(directory / 'predictions.csv', names, labels, conditions)
    return names, labels, selected, by_condition, predictions, identities


def load_shared_sampling(args, names, labels):
    """Keep the saved view draws and seed 2026 windows while allowing new checkpoints."""
    directory = args.shared_sampling
    manifest = directory / 'mask_manifest.csv'
    sampling_file = directory / 'sampling.npz'
    previous = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    historical_hash = previous['data_sha256']
    data_hash = sha256(args.data_path) if args.data_path is not None else historical_hash
    with np.load(sampling_file, allow_pickle=False) as archive:
        sampling = dict(archive)
    if (not previous.get('full_xsub') or previous.get('views') != VIEWS or previous.get('frames_per_view') != SEG
            or historical_hash != data_hash or str(sampling['data_sha256']) != historical_hash
            or int(sampling['sampling_seed']) != previous.get('sampling_seed')
            or sha256(manifest) != previous.get('mask_manifest_sha256')
            or not np.array_equal(sampling['sample_ids'], names) or not np.array_equal(sampling['labels'], labels)
            or any(sampling[key].shape != (len(names), VIEWS, SEG) for key in ('person_slots', 'view_raw_frames'))):
        raise ValueError('Shared sampling differs from the audited NTU60 test data or view configuration')
    saved, _ = read_windows(manifest)
    limit = args.limit or len(names)
    names, labels = names[:limit], labels[:limit]
    lengths = sampling['observed_raw_frames'][:limit].max(axis=1) + 1
    if (lengths < 1).any():
        raise ValueError('A test sample has no observed raw frames')
    windows = {}
    path = args.output / 'mask_manifest.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('sample_id', 'label', 'seed', 'nominal_frames', 'raw_length', 'start_raw_0based',
                         'actual_frames'))
        for seed, frames in [(0, 0)] + [(seed, n) for seed in args.mask_seeds for n in FRAME_COUNTS[1:]]:
            if (seed, frames) in saved:
                rows = np.array([saved[seed, frames][name] for name in names])
                if not np.array_equal(rows[:, 0], labels):
                    raise ValueError('Shared mask labels disagree with saved sampling')
                starts, widths = rows[:, 1], rows[:, 2]
            else:
                starts, widths = mask_windows(names, lengths, frames, seed)
            windows[seed, frames] = starts, widths
            writer.writerows((name, y, seed, frames, length, start, width)
                             for name, y, length, start, width in zip(names, labels, lengths, starts, widths))
    identities = dict(data_sha256=data_hash, checkpoint_sha256=sha256(args.checkpoint),
                      sampling_sha256=sha256(sampling_file), mask_manifest_sha256=sha256(path))
    selected = {k: sampling[k][:limit] for k in ('person_slots', 'view_raw_frames', 'observed_raw_frames')}
    return names, labels, selected, windows, None, identities


def official_saved_test_ids(reference):
    all_names = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    official = sorted(name for name in all_names if int(name[9:12]) not in NTU60_TRAIN_SUBJECTS)
    with np.load(reference / 'sampling.npz', allow_pickle=False) as archive:
        names, labels = archive['sample_ids'], archive['labels']
    if sorted(names) != official or not np.array_equal(labels, [int(name[-3:]) - 1 for name in names]):
        raise ValueError('Saved sample IDs and labels do not match the official test split')
    return names, labels


def rebuild_view_tracks(x, names, sampling, raw_dir, include_timeline=False, populate_coordinates=False):
    slots = sampling['person_slots']
    raw_views = sampling['view_raw_frames']
    tracks = np.full(slots.shape, -1, dtype=np.int16)
    timeline = None
    if include_timeline:
        raw_frames = np.full((len(x), 2 * x.shape[1]), -1, dtype=np.int16)
        raw_tracks = np.full_like(raw_frames, -1)
        origin_frames = np.empty(len(x), dtype=np.int16)
        timeline = raw_frames, raw_tracks, origin_frames
    with TemporaryDirectory(prefix='gcn-mamba-tracks-') as tmp, load_sgn_preprocessing(Path(tmp)) as preprocessing:
        for i, name in enumerate(names):
            if populate_coordinates:
                joints, frames, ids, *origin = read_sgn_sequence(raw_dir, name, preprocessing, capture_tracks=True,
                                                                capture_origin=include_timeline)
                fill_skeleton_row(x[i], joints, name)
                occupied = np.any(x[i, :len(joints)].reshape(len(joints), 2, 75), axis=2)
                observed = np.unique(frames[occupied])
                saved_observed = sampling['observed_raw_frames'][i]
                if not np.array_equal(observed, saved_observed[saved_observed >= 0]):
                    raise ValueError(f'{name}: rebuilt raw timeline differs from the saved clean timeline')
            else:
                _, frames, ids, *origin = verified_sgn_sequence(x[i], name, i, raw_dir, preprocessing,
                                                                capture_tracks=True, capture_origin=include_timeline)
            valid = slots[i] >= 0
            sampled = slots[i, valid]
            if (np.any(sampled >= frames.size) or np.any(ids.reshape(-1)[sampled] < 0)
                    or (populate_coordinates and not occupied.ravel()[sampled].all())
                    or not np.array_equal(raw_views[i, valid], frames.reshape(-1)[sampled])):
                raise ValueError(f'{name}: track mapping differs from the saved native views')
            tracks[i, valid] = ids.reshape(-1)[sampled]
            if include_timeline:
                raw_frames[i, :frames.size] = frames.ravel()
                raw_tracks[i, :ids.size] = ids.ravel()
                origin_frames[i] = origin[0]
            if (i + 1) % 1000 == 0 or i + 1 == len(names):
                print(f'RAW_TRACK_MAP {i + 1}/{len(names)}', flush=True)
    return tracks, timeline


def views_to_logits(model, encoded):
    tokens, temporal = encoded
    return model.classify_tokens(model.mamba(tokens), temporal)


def intervention_logits(model, encoded, prepared, missing, elapsed, decay):
    _, temporal = encoded
    output = masked_scan(model.mamba, prepared, missing, elapsed, decay)
    return model.classify_tokens(output, temporal)


def joint_major(values):
    clips = torch.from_numpy(values.reshape(-1, SEG)).cuda()
    return clips.repeat(1, 25)


def score_motion_interventions(model, clips, encoded, batch, frame_ids, tracks, missing, starts, methods, decay):
    cadence, elapsed = cadence_and_elapsed(frame_ids, missing, starts)
    mask_gpu, elapsed_gpu = joint_major(missing), joint_major(elapsed)
    repaired = repaired_velocity(batch, frame_ids, tracks, missing, cadence)
    repaired_gpu = torch.from_numpy(repaired.reshape(-1, SEG, 75)).cuda()
    speed_encoded = model.encode_tokens(clips, velocity=repaired_gpu)
    speed_prepared = prepare_scan(model.mamba, speed_encoded[0])
    scores = {}
    if 'A_freeze' in methods:
        prepared = prepare_scan(model.mamba, encoded[0])
        scores['A_freeze'] = intervention_logits(model, encoded, prepared, mask_gpu, elapsed_gpu, 0.)
        scores['A_velocity'] = views_to_logits(model, speed_encoded)
    if 'A_freeze_velocity' in methods:
        scores['A_freeze_velocity'] = intervention_logits(model, speed_encoded, speed_prepared,
                                                          mask_gpu, elapsed_gpu, 0.)
    else:
        scores['A_state'] = intervention_logits(model, encoded, prepared, mask_gpu, elapsed_gpu, decay)
        scores['A_state_velocity'] = intervention_logits(model, speed_encoded, speed_prepared,
                                                         mask_gpu, elapsed_gpu, decay)
    return scores


def score_batch(model, batch, frame_ids, tracks, missing, starts, methods, decay, verify_clean=False,
                interpolated=None, sampled=None, verify_gate=False):
    clips = torch.from_numpy(batch.reshape(-1, SEG, 75)).cuda()
    encoded = model.encode_tokens(clips)
    native = views_to_logits(model, encoded)
    if not missing.any() and not verify_clean:
        return dict.fromkeys(methods, native), 0.

    scores = {'A': native}
    if 'A_freeze' in methods or 'A_freeze_velocity' in methods:
        scores.update(score_motion_interventions(model, clips, encoded, batch, frame_ids, tracks, missing, starts,
                                                 methods, decay))
    if interpolated is not None:
        repaired, filled = interpolated
        repaired_clips = torch.from_numpy(repaired.reshape(-1, SEG, 75)).cuda()
        interpolated_encoded = model.encode_tokens(repaired_clips)
        scores['A_interpolation'] = views_to_logits(model, interpolated_encoded)
        if sampled is not None:
            sampled_clips = torch.from_numpy(sampled.reshape(-1, SEG, 75)).cuda()
            scores['A_interpolation_sampled'] = views_to_logits(model, model.encode_tokens(sampled_clips))
            tokens, temporal = interpolated_encoded
            prepared = prepare_scan(model.mamba, tokens)
            filled_gpu = joint_major(filled)
            if verify_gate:
                unit_output = gated_write_scan(model.mamba, prepared, filled_gpu, 1.)
                torch.testing.assert_close(model.classify_tokens(unit_output, temporal), scores['A_interpolation'],
                                           atol=3e-4, rtol=3e-4)
            output = gated_write_scan(model.mamba, prepared, filled_gpu, INTERPOLATION_WRITE_STRENGTH)
            scores['A_interpolation_gated'] = model.classify_tokens(output, temporal)
    if verify_clean:
        differences = []
        for logits in scores.values():
            torch.testing.assert_close(logits, native, atol=3e-4, rtol=3e-4)
            differences.append((logits - native).abs().max().item())
        return dict.fromkeys(methods, native), max(differences)
    return scores, 0.


@torch.inference_mode()
def predict_condition(model, x, sampling, tracks, starts, widths, batch_size, methods, decay, timeline=None,
                      visible_origin=False):
    slots = sampling['person_slots']
    times = sampling['view_raw_frames']
    missing = apply_windows(times, starts, widths)
    predictions = {method: np.empty(len(x), dtype=np.int16) for method in methods}
    clean = not np.any(widths)
    max_difference = 0.
    gate_verified = False
    tick = perf_counter()
    for i in range(0, len(x), batch_size):
        take = slice(i, i + batch_size)
        sequences = x[take]
        if visible_origin:
            raw_frames, _, origin = timeline
            sequences = recenter_visible_poses(sequences, raw_frames[take], origin[take], starts[take], widths[take])
        batch = input_views(sequences, slots[take], missing[take])
        verify_clean = clean and i == 0
        interpolated = None
        sampled = None
        if timeline is not None and (missing[take].any() or verify_clean):
            raw_frames, raw_tracks = timeline[:2]
            interpolated = interpolated_views(batch, sequences, slots[take], missing[take], raw_frames[take],
                                              raw_tracks[take], starts[take], widths[take])
            if 'A_interpolation_sampled' in methods:
                sampled = sampled_interpolated_views(batch, times[take], tracks[take], missing[take], starts[take],
                                                     widths[take])
        scores, difference = score_batch(model, batch, times[take], tracks[take], missing[take], starts[take],
                                         methods, decay, verify_clean=verify_clean, interpolated=interpolated,
                                         sampled=sampled, verify_gate=sampled is not None and not gate_verified)
        gate_verified |= sampled is not None
        max_difference = max(max_difference, difference)
        logits = torch.stack([scores[method].reshape(len(batch), VIEWS, 60).mean(dim=1) for method in methods])
        if not torch.isfinite(logits).all():
            raise RuntimeError(f'Non-finite predictions beginning at sample row {i}')
        labels = logits.topk(1, dim=2).indices.squeeze(-1).cpu().numpy()
        for method, predicted in zip(methods, labels):
            predictions[method][take] = predicted
    return predictions, max_difference, perf_counter() - tick


def export_results(out, rows, identities, args, n, clean_difference):
    write_csv(out / 'metrics.csv', tuple(rows[0]), rows)
    headers = ('mask_seed', 'method', *(f'top1_{n}' for n in FRAME_COUNTS), 'occluded_mean', 'short_gap_mean',
               'long_gap_mean', 'long_gap_gain_pp')
    table = []
    top1 = {(row['seed'], row['frames'], row['method']): row['top1'] for row in rows}
    for seed in args.mask_seeds:
        baseline_long = mean(top1[seed, frames, 'A'] for frames in FRAME_COUNTS[3:])
        for method in PROFILES[args.profile]:
            scores = [top1[0 if frames == 0 else seed, frames, method] for frames in FRAME_COUNTS]
            long_gap = mean(scores[3:])
            table.append(dict(zip(headers, (seed, method, *scores, mean(scores[1:]), mean(scores[1:3]),
                                            long_gap, long_gap - baseline_long))))
    write_csv(out / 'comparison.csv', headers, table)
    md = ['# 共享窗口下的 GCN-Mamba 推理消融', '',
          f'样本数 {n}。精度为 Top-1 (%)，提升为百分点。', '',
          '| 遮挡种子 | 方法 | 0 帧 | 10 帧 | 20 帧 | 30 帧 | 40 帧 | 50 帧 | 遮挡均值 | 10–20 帧均值 | '
          '30–50 帧均值 | 30–50 帧增益 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in table:
        md.append('| ' + ' | '.join([str(row['mask_seed']), row['method'], *(f'{row[k]:.3f}' for k in headers[2:])])
                  + ' |')
    (out / 'comparison.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    summary = dict(**identities, samples=n, full_xsub=n == N_TEST, mask_seeds=args.mask_seeds, views=VIEWS,
                   frames_per_view=SEG, profile=args.profile, reference=str(args.reference),
                   decay_per_raw_frame=args.decay_per_raw_frame if args.profile == 'original' else 0.,
                   clean_max_abs_logit_diff_first_batch=clean_difference, clean_top1_shared=True,
                   baseline_prediction_parity_all_conditions=args.reference is not None,
                   precision='fp32, TF32 disabled', table=table)
    if 'A_interpolation' in PROFILES[args.profile]:
        summary['interpolation'] = ('Offline linear interpolation of SGN-preprocessed coordinates on original frame '
                                    'timestamps, using nearest visible poses with the same original Kinect track ID '
                                    'before and after the mask. One anchor is copied; zero anchors stay zero. '
                                    'The audited clean-derived track map and sampling indices are shared.')
    if args.profile == 'interpolation-gate':
        summary['sampled_interpolation'] = 'Anchors restricted to visible tokens of the same track within each view.'
        summary['interpolation_write_strength'] = INTERPOLATION_WRITE_STRENGTH
        summary['gated_update'] = 'Only B is scaled at successfully filled tokens; the transition and readout are unchanged.'
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


def evaluate(args):
    from model_Mamba import GCN_Mamba

    loader = load_shared_sampling if args.shared_sampling is not None else load_protocol
    if args.coordinates_from_raw:
        test_ids, y = official_saved_test_ids(args.shared_sampling)
    else:
        x, y = load_ntu60_cs_npz(args.data_path, splits=('test',))
        test_ids = test_names(args.data_path, y)
    names, labels, sampling, windows, reference, identities = loader(args, test_ids, y)
    x = (np.empty((len(names), 300, 150), dtype=np.float32) if args.coordinates_from_raw else x[:len(names)])
    methods = PROFILES[args.profile]
    tracks, timeline = rebuild_view_tracks(x, names, sampling, args.raw_dir,
                                           include_timeline='A_interpolation' in methods,
                                           populate_coordinates=args.coordinates_from_raw)
    if args.coordinates_from_raw:
        identities.update(historical_npz_sha256=identities['data_sha256'],
                          data_sha256=skeleton_split_sha256(x, labels), data_source='raw_sgn_coordinates')
    np.savez_compressed(args.output / 'sampled_tracks.npz', sample_ids=names, track_ids=tracks, **identities)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GCN_Mamba(60, 'NTU', SEG, SimpleNamespace(train=0, batch_size=args.batch_size)).cuda().eval()
    provenance = load_model_weights(model, args.checkpoint)
    if args.shared_sampling is not None:
        held_out = tuple(provenance['validation_subjects'] or ())
        independent = held_out == NTU60_VAL_SUBJECTS and provenance['training_seed'] is not None
        if not independent and not args.allow_historical_weights:
            raise ValueError('The shared-sampling run requires an internal-validation checkpoint. '
                             'Use --allow-historical-weights only for the exploratory normalization audit.')
        identities.update(checkpoint_provenance=provenance, independent_validation=independent,
                          normalization='visible_origin' if args.visible_origin else 'original_sgn',
                          sampling_reference=str(args.shared_sampling))
    rows = []
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'sample_id', 'label', 'seed', 'frames', 'prediction', 'correct',
                         'original_origin_occluded'))
        for (seed, frames), (starts, widths) in windows.items():
            print(f'CONDITION_START seed={seed} frames={frames} samples={len(names)}', flush=True)
            predictions, clean_difference, seconds = predict_condition(
                model, x, sampling, tracks, starts, widths, args.batch_size, methods, args.decay_per_raw_frame,
                timeline=timeline, visible_origin=args.visible_origin)
            if reference is not None:
                different = np.flatnonzero(predictions['A'] != reference[seed, frames])
                if different.size:
                    raise RuntimeError(f'A differs from the saved baseline at {different.size} predictions '
                                       f'for {frames} frames, first {names[different[0]]}')
            origin_covered = (apply_windows(timeline[2], starts, widths) if timeline is not None
                              else np.zeros(len(labels), dtype=bool))
            scores = {method: float(100 * np.mean(pred == labels)) for method, pred in predictions.items()}
            if frames == 0:
                reference_clean = scores['A']
                parity_error = clean_difference
                print(f'CLEAN_PARITY_OK top1={reference_clean:.3f} max_abs_logit_diff={parity_error:.6g}', flush=True)
            for method, pred in predictions.items():
                score = scores[method]
                controls = {f'gain_vs_{name}_pp': score-scores[f'A_{name}']
                            for name in ('freeze', 'velocity', 'interpolation') if f'A_{name}' in scores}
                rows.append(dict(method=method, seed=seed, frames=frames, samples=len(names), top1=score,
                                 drop_pp=reference_clean-score, gain_vs_a_pp=score-scores['A'],
                                 **controls, origin_occluded_samples=int(origin_covered.sum()),
                                 top1_origin_occluded=float(100 * np.mean(pred[origin_covered] == labels[origin_covered]))
                                 if origin_covered.any() else '', condition_seconds=seconds))
                writer.writerows((method, name, y, seed, frames, p, int(y == p), int(covered))
                                 for name, y, p, covered in zip(names, labels, pred, origin_covered))
                print(f'ABLATION seed={seed} method={method} frames={frames} top1={score:.3f} '
                      f'gain_vs_a={score-scores["A"]:+.3f}', flush=True)
    export_results(args.output, rows, identities, args, len(names), parity_error)
    print(f'ABLATION_OK samples={len(names)} conditions={len(windows)} methods={len(methods)} {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('raw-dir', 'checkpoint', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    coordinates = parser.add_mutually_exclusive_group(required=True)
    coordinates.add_argument('--data-path', type=Path)
    coordinates.add_argument('--coordinates-from-raw', action='store_true')
    protocol = parser.add_mutually_exclusive_group(required=True)
    protocol.add_argument('--reference', type=Path)
    protocol.add_argument('--shared-sampling', type=Path)
    parser.add_argument('--visible-origin', action='store_true')
    parser.add_argument('--allow-historical-weights', action='store_true')
    parser.add_argument('--mask-seeds', '--mask-seed', type=int, nargs='+', default=[2026])
    parser.add_argument('--profile', choices=PROFILES, default='original')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--decay-per-raw-frame', type=float, default=0.05)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.coordinates_from_raw and args.shared_sampling is None:
        parser.error('--coordinates-from-raw requires --shared-sampling')
    if args.visible_origin and (args.shared_sampling is None or 'A_interpolation' not in PROFILES[args.profile]):
        parser.error('--visible-origin requires shared sampling and an interpolation profile')
    if (args.batch_size < 1 or not math.isfinite(args.decay_per_raw_frame) or args.decay_per_raw_frame <= 0
            or any(seed < 1 for seed in args.mask_seeds) or len(set(args.mask_seeds)) != len(args.mask_seeds)
            or (args.limit is not None and not 1 <= args.limit <= N_TEST)):
        parser.error('Require positive, unique mask seeds, positive batch size and decay rate, and valid sample limit')
    if not torch.cuda.is_available():
        parser.exit(1, 'The AutoDL CUDA Mamba environment is required.\n')
    args.raw_dir = args.raw_dir.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evaluate(args)


if __name__ == '__main__':
    main()
