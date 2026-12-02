"""Run five paired GCN-Mamba inference ablations on an audited raw-frame manifest."""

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

from data import load_ntu60_cs_npz
from evaluate_aclnet_occlusion import read_windows
from evaluate_frame_occlusion import (N_TEST, SEG, VIEWS, apply_windows, input_views, sha256,
                                      test_names, verified_sgn_sequence)
from frame_occlusion_report import FRAME_COUNTS, write_csv
from main_Mamba import load_model_weights
from prepare_ntu60_cs import load_sgn_preprocessing
from state_ablation import cadence_and_elapsed, masked_scan, prepare_scan, repaired_velocity


METHODS = ('A', 'A_freeze', 'A_state', 'A_velocity', 'A_state_velocity')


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
    if args.mask_seed not in seeds or set(windows[0, 0]) != set(names):
        raise ValueError('The baseline manifest has different sample IDs or does not include this seed')
    conditions = [(0, 0)] + [(args.mask_seed, n) for n in FRAME_COUNTS[1:]]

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


def rebuild_view_tracks(x, names, sampling, raw_dir):
    slots = sampling['person_slots']
    raw_views = sampling['view_raw_frames']
    tracks = np.full(slots.shape, -1, dtype=np.int16)
    with TemporaryDirectory(prefix='gcn-mamba-tracks-') as tmp, load_sgn_preprocessing(Path(tmp)) as preprocessing:
        for i, name in enumerate(names):
            _, frames, ids = verified_sgn_sequence(x[i], name, i, raw_dir, preprocessing, capture_tracks=True)
            valid = slots[i] >= 0
            sampled = slots[i, valid]
            if (np.any(sampled >= frames.size) or np.any(ids.reshape(-1)[sampled] < 0)
                    or not np.array_equal(raw_views[i, valid], frames.reshape(-1)[sampled])):
                raise ValueError(f'{name}: track mapping differs from the saved native views')
            tracks[i, valid] = ids.reshape(-1)[sampled]
            if (i + 1) % 1000 == 0 or i + 1 == len(names):
                print(f'RAW_TRACK_MAP {i + 1}/{len(names)}', flush=True)
    return tracks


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


def score_batch(model, batch, frame_ids, tracks, missing, starts, decay, verify_clean=False):
    clips = torch.from_numpy(batch.reshape(-1, SEG, 75)).cuda()
    encoded = model.encode_tokens(clips)
    native = views_to_logits(model, encoded)
    if not missing.any() and not verify_clean:
        return dict.fromkeys(METHODS, native), 0.

    cadence, elapsed = cadence_and_elapsed(frame_ids, missing, starts)
    mask_gpu, elapsed_gpu = joint_major(missing), joint_major(elapsed)
    repaired = repaired_velocity(batch, frame_ids, tracks, missing, cadence)
    repaired_gpu = torch.from_numpy(repaired.reshape(-1, SEG, 75)).cuda()
    speed_encoded = model.encode_tokens(clips, velocity=repaired_gpu)
    prepared = prepare_scan(model.mamba, encoded[0])
    speed_prepared = prepare_scan(model.mamba, speed_encoded[0])
    scores = {'A': native, 'A_freeze': intervention_logits(model, encoded, prepared, mask_gpu, elapsed_gpu, 0.),
              'A_state': intervention_logits(model, encoded, prepared, mask_gpu, elapsed_gpu, decay),
              'A_velocity': views_to_logits(model, speed_encoded),
              'A_state_velocity': intervention_logits(model, speed_encoded, speed_prepared, mask_gpu, elapsed_gpu,
                                                      decay)}
    if verify_clean:
        differences = []
        for logits in scores.values():
            torch.testing.assert_close(logits, native, atol=3e-4, rtol=3e-4)
            differences.append((logits - native).abs().max().item())
        return dict.fromkeys(METHODS, native), max(differences)
    return scores, 0.


@torch.inference_mode()
def predict_condition(model, x, sampling, tracks, starts, widths, batch_size, decay):
    slots = sampling['person_slots']
    times = sampling['view_raw_frames']
    missing = apply_windows(times, starts, widths)
    predictions = {method: np.empty(len(x), dtype=np.int16) for method in METHODS}
    clean = not np.any(widths)
    max_difference = 0.
    tick = perf_counter()
    for i in range(0, len(x), batch_size):
        take = slice(i, i + batch_size)
        batch = input_views(x[take], slots[take], missing[take])
        scores, difference = score_batch(model, batch, times[take], tracks[take], missing[take], starts[take], decay,
                                         verify_clean=clean and i == 0)
        max_difference = max(max_difference, difference)
        logits = torch.stack([values.reshape(len(batch), VIEWS, 60).mean(dim=1) for values in scores.values()])
        if not torch.isfinite(logits).all():
            raise RuntimeError(f'Non-finite predictions beginning at sample row {i}')
        labels = logits.topk(1, dim=2).indices.squeeze(-1).cpu().numpy()
        for method, predicted in zip(METHODS, labels):
            predictions[method][take] = predicted
    return predictions, max_difference, perf_counter() - tick


def export_results(out, rows, identities, args, n, clean_difference):
    write_csv(out / 'metrics.csv', tuple(rows[0]), rows)
    headers = ('method', *(f'top1_{n}' for n in FRAME_COUNTS), 'occluded_mean', 'long_gap_mean', 'long_gap_gain_pp')
    table = []
    baseline_long = mean(row['top1'] for row in rows if row['method'] == 'A' and row['frames'] >= 30)
    for method in METHODS:
        scores = [row['top1'] for row in rows if row['method'] == method]
        long_gap = mean(scores[3:])
        table.append(dict(zip(headers, (method, *scores, mean(scores[1:]), long_gap, long_gap - baseline_long))))
    write_csv(out / 'comparison.csv', headers, table)
    md = ['# 共享窗口下的五组 GCN-Mamba 推理消融', '',
          f'样本数 {n}，遮挡种子 {args.mask_seed}。精度为 Top-1 (%)，提升为百分点。', '',
          '| 方法 | 0 帧 | 10 帧 | 20 帧 | 30 帧 | 40 帧 | 50 帧 | 遮挡均值 | 30–50 帧均值 | 30–50 帧增益 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in table:
        md.append('| ' + ' | '.join([row['method'], *(f'{row[k]:.3f}' for k in headers[1:])]) + ' |')
    (out / 'comparison.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    summary = dict(**identities, samples=n, full_xsub=n == N_TEST, mask_seed=args.mask_seed, views=VIEWS,
                   frames_per_view=SEG, decay_per_raw_frame=args.decay_per_raw_frame,
                   clean_max_abs_logit_diff_first_batch=clean_difference, clean_top1_shared=True,
                   baseline_prediction_parity_all_conditions=True, precision='fp32, TF32 disabled', table=table)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


def evaluate(args):
    from model_Mamba import GCN_Mamba

    x, y = load_ntu60_cs_npz(args.data_path, splits=('test',))
    names, labels, sampling, windows, reference, identities = load_protocol(args, test_names(args.data_path, y), y)
    x = x[:len(names)]
    tracks = rebuild_view_tracks(x, names, sampling, args.raw_dir)
    np.savez_compressed(args.output / 'sampled_tracks.npz', sample_ids=names, track_ids=tracks, **identities)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GCN_Mamba(60, 'NTU', SEG, SimpleNamespace(train=0, batch_size=args.batch_size)).cuda().eval()
    load_model_weights(model, args.checkpoint)
    rows = []
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'sample_id', 'label', 'seed', 'frames', 'prediction', 'correct'))
        for (seed, frames), (starts, widths) in windows.items():
            print(f'CONDITION_START seed={seed} frames={frames} samples={len(names)}', flush=True)
            predictions, clean_difference, seconds = predict_condition(
                model, x, sampling, tracks, starts, widths, args.batch_size, args.decay_per_raw_frame)
            different = np.flatnonzero(predictions['A'] != reference[seed, frames])
            if different.size:
                raise RuntimeError(f'A differs from the saved baseline at {different.size} predictions '
                                   f'for {frames} frames, first {names[different[0]]}')
            scores = {method: float(100 * np.mean(pred == labels)) for method, pred in predictions.items()}
            if frames == 0:
                reference_clean = scores['A']
                parity_error = clean_difference
                print(f'CLEAN_PARITY_OK top1={reference_clean:.3f} max_abs_logit_diff={parity_error:.6g}', flush=True)
            for method, pred in predictions.items():
                score = scores[method]
                rows.append(dict(method=method, seed=seed, frames=frames, samples=len(names), top1=score,
                                 drop_pp=reference_clean-score, gain_vs_a_pp=score-scores['A'],
                                 all_five_condition_seconds=seconds))
                writer.writerows((method, name, y, seed, frames, p, int(y == p))
                                 for name, y, p in zip(names, labels, pred))
                print(f'ABLATION method={method} frames={frames} top1={score:.3f} '
                      f'gain_vs_a={score-scores["A"]:+.3f}', flush=True)
    export_results(args.output, rows, identities, args, len(names), parity_error)
    print(f'ABLATION_OK samples={len(names)} conditions={len(windows)} methods={len(METHODS)} {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-path', 'raw-dir', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--mask-seed', type=int, default=2026)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--decay-per-raw-frame', type=float, default=0.05)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if (args.batch_size < 1 or not math.isfinite(args.decay_per_raw_frame) or args.decay_per_raw_frame <= 0
            or (args.limit is not None and not 1 <= args.limit <= N_TEST)):
        parser.error('Require a positive batch size, finite positive decay rate and valid sample limit')
    if not torch.cuda.is_available():
        parser.exit(1, 'The AutoDL CUDA Mamba environment is required.\n')
    args.raw_dir = args.raw_dir.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evaluate(args)


if __name__ == '__main__':
    main()
