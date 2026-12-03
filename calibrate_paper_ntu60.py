"""Calibrate write gates on held-out subjects, then run one locked NTU60 test."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch

from data import NTU60_STATS, NTU60_TRAIN_SUBJECTS, NTU60_VAL_SUBJECTS, skeleton_split_sha256
from evaluate_frame_occlusion import N_TEST, SEG, VIEWS, apply_windows, input_views, mask_windows, native_view_slots, sha256
from evaluate_state_ablation import joint_major, load_shared_sampling, official_saved_test_ids, rebuild_view_tracks
from frame_occlusion_report import FRAME_COUNTS, write_csv
from main_Mamba import load_model_weights
from prepare_ntu60_cs import fill_skeleton_row, load_sgn_preprocessing, read_sgn_sequence
from report_formal_ntu60 import clustered_ci
from state_ablation import (interpolated_views, prepare_scan, recenter_visible_poses, sampled_interpolated_views,
                            source_gated_write_scan)


GRID = (0., 0.25, 0.5, 0.75, 1.)
PAIR_GRID = tuple(product(GRID, repeat=2))  # single anchor, double anchor
LONG_GAPS = (30, 40, 50)
VAL_MASK_SEED = 3107
TEST_MASK_SEED = 2029
SAMPLING_SEED = 1337
BOOTSTRAP_DRAWS = 5000


class Split(NamedTuple):
    x: np.ndarray
    names: np.ndarray
    labels: np.ndarray
    slots: np.ndarray
    times: np.ndarray
    timeline: tuple


def load_validation(prior_training, raw):
    all_names = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    expected_val = sorted(name for name in all_names if int(name[9:12]) in NTU60_VAL_SUBJECTS)
    expected_train = sorted(name for name in all_names if int(name[9:12]) in NTU60_TRAIN_SUBJECTS
                            and int(name[9:12]) not in NTU60_VAL_SUBJECTS)
    with np.load(prior_training / 'subject_split.npz', allow_pickle=False) as split:
        names = split['val_ids']
        if (sorted(names) != expected_val or sorted(split['train_ids']) != expected_train
                or int(split['seed']) != 1337 or tuple(split['val_subjects']) != NTU60_VAL_SUBJECTS):
            raise ValueError('Saved training and validation IDs do not match the held-out subject split')

    x = np.empty((len(names), 300, 150), dtype=np.float32)
    slots = np.empty((len(names), VIEWS, SEG), dtype=np.int16)
    times = np.full_like(slots, -1)
    frames = np.full((len(names), 600), -1, dtype=np.int16)
    tracks = np.full_like(frames, -1)
    origins = np.empty(len(names), dtype=np.int16)
    lengths = np.empty(len(names), dtype=np.int16)
    rng = np.random.RandomState(SAMPLING_SEED)
    with TemporaryDirectory(prefix='ntu60-paper-val-') as tmp, load_sgn_preprocessing(Path(tmp)) as preprocessing:
        for i, name in enumerate(names):
            joints, frame_ids, track_ids, origins[i] = read_sgn_sequence(
                raw, name, preprocessing, capture_tracks=True, capture_origin=True)
            fill_skeleton_row(x[i], joints, name)
            frames[i, :frame_ids.size] = frame_ids.ravel()
            tracks[i, :track_ids.size] = track_ids.ravel()
            slots[i] = native_view_slots(x[i], rng)
            valid = slots[i] >= 0
            times[i, valid] = frames[i, slots[i, valid]]
            occupied = np.any(x[i].reshape(-1, 75), axis=1)
            if np.any(frames[i, occupied] < 0) or np.any(tracks[i, occupied] < 0):
                raise ValueError(f'{name}: validation skeleton has no raw frame or track ID')
            lengths[i] = frames[i, occupied].max() + 1
            if (i + 1) % 1000 == 0 or i + 1 == len(names):
                print(f'PAPER_VAL_RAW {i + 1}/{len(names)}', flush=True)
    labels = np.array([int(name[-3:]) - 1 for name in names])
    return Split(x, names, labels, slots, times, (frames, tracks, origins)), lengths


def gate_key(pair):
    return f'gate_{pair[0]:g}_{pair[1]:g}'


def select_coefficients(validation_correct):
    scores = {}
    for pair in PAIR_GRID:
        scores[pair] = int(validation_correct[gate_key(pair)].sum())

    def rank(pair):
        return (-scores[pair], abs(pair[0] - 0.5) + abs(pair[1] - 0.5), pair)

    best_global = min((pair for pair in PAIR_GRID if pair[0] == pair[1]), key=rank)
    best_source = min((pair for pair in PAIR_GRID if pair[0] != pair[1]), key=rank)
    selected = 'source_gate' if scores[best_source] > scores[best_global] else 'best_global_gate'
    return best_global, best_source, selected


def encode(model, batch):
    x = torch.from_numpy(batch.reshape(-1, SEG, 75)).cuda()
    return model.encode_tokens(x)


def classify(model, encoded):
    tokens, temporal = encoded
    return model.classify_tokens(model.mamba(tokens), temporal)


@torch.inference_mode()
def predict(model, split, starts, widths, pairs, batch_size, full):
    methods = (['zero', 'sampled_linear'] if full else []) + ['nearest', *(gate_key(pair) for pair in pairs)]
    outputs = {method: np.empty(len(split.names), dtype=np.int16) for method in methods}
    raw_frames, raw_tracks, origins = split.timeline
    missing = apply_windows(split.times, starts, widths)
    verified = False
    for i in range(0, len(split.names), batch_size):
        rows = slice(i, i + batch_size)
        sequences = recenter_visible_poses(split.x[rows], raw_frames[rows], origins[rows], starts[rows], widths[rows])
        masked = missing[rows]
        base = input_views(sequences, split.slots[rows], masked)
        if not masked.any():
            scores = dict.fromkeys(methods, classify(model, encode(model, base)))
        else:
            inputs = (base, sequences, split.slots[rows], masked, raw_frames[rows], raw_tracks[rows],
                      starts[rows], widths[rows])
            nearest, _ = interpolated_views(*inputs, nearest=True)
            linear, source = interpolated_views(*inputs, distinguish_sources=True)
            scores = {'nearest': classify(model, encode(model, nearest))}
            if full:
                native_tracks = np.take_along_axis(raw_tracks[rows, None, :], np.maximum(split.slots[rows], 0), axis=2)
                native_tracks[split.slots[rows] < 0] = -1
                sampled = sampled_interpolated_views(base, split.times[rows], native_tracks, masked,
                                                    starts[rows], widths[rows])
                scores['zero'] = classify(model, encode(model, base))
                scores['sampled_linear'] = classify(model, encode(model, sampled))
            encoded = encode(model, linear)
            tokens, temporal = encoded
            ungated = classify(model, encoded)
            prepared = prepare_scan(model.mamba, tokens)
            anchor_counts = joint_major(source)
            if not verified:
                unit = source_gated_write_scan(model.mamba, prepared, anchor_counts, tokens.new_ones(3))
                torch.testing.assert_close(model.classify_tokens(unit, temporal), ungated, atol=3e-4, rtol=3e-4)
                verified = True
            for pair in pairs:
                if pair == (1., 1.):
                    score = ungated
                else:
                    update = source_gated_write_scan(model.mamba, prepared, anchor_counts, tokens.new_tensor((1., *pair)))
                    score = model.classify_tokens(update, temporal)
                scores[gate_key(pair)] = score
        logits = torch.stack([scores[method].reshape(len(base), VIEWS, 60).mean(dim=1) for method in methods])
        if not torch.isfinite(logits).all():
            raise ValueError(f'Non-finite scores at row {i}')
        for method, predicted in zip(methods, logits.argmax(dim=2).cpu().numpy()):
            outputs[method][rows] = predicted
        if (i // batch_size + 1) % 25 == 0:
            print(f'PAPER_BATCH samples={i + len(base)}/{len(split.names)}', flush=True)
    return outputs


def calibrate(model, split, lengths, batch_size, output):
    validation = {}
    with (output / 'validation_mask_manifest.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('sample_id', 'label', 'seed', 'nominal_frames', 'raw_length', 'start_raw_0based', 'actual_frames'))
        for frames in LONG_GAPS:
            starts, widths = mask_windows(split.names, lengths, frames, VAL_MASK_SEED)
            writer.writerows((name, y, VAL_MASK_SEED, frames, n, start, width)
                             for name, y, n, start, width in zip(split.names, split.labels, lengths, starts, widths))
            print(f'PAPER_VAL_START frames={frames} pairs={len(PAIR_GRID)}', flush=True)
            predictions = predict(model, split, starts, widths, PAIR_GRID, batch_size, full=False)
            for method, values in predictions.items():
                validation.setdefault(method, []).append(values == split.labels)
    arrays = {method: np.stack(rows) for method, rows in validation.items()}
    coeff = {gate_key(pair): pair for pair in PAIR_GRID}
    rows = [dict(method=method, single_anchor=coeff.get(method, ('', ''))[0],
                 double_anchor=coeff.get(method, ('', ''))[1], top1_30=100 * correct[0].mean(),
                 top1_40=100 * correct[1].mean(), top1_50=100 * correct[2].mean(), long_gap_top1=100 * correct.mean())
            for method, correct in arrays.items()]
    write_csv(output / 'validation_scores.csv', tuple(rows[0]), rows)
    return select_coefficients(arrays)


def load_test(args, checkpoint, previous):
    ids, labels = official_saved_test_ids(args.shared_sampling)
    options = SimpleNamespace(shared_sampling=args.shared_sampling, data_path=None, checkpoint=checkpoint,
                              output=args.output, limit=None, mask_seeds=[TEST_MASK_SEED])
    names, labels, sampling, windows, _, identities = load_shared_sampling(options, ids, labels)
    if len(names) != N_TEST or identities['sampling_sha256'] != previous['sampling_sha256']:
        raise ValueError('Official test samples or sampling archive differ from the completed A4 run')
    x = np.empty((len(names), 300, 150), dtype=np.float32)
    _, timeline = rebuild_view_tracks(x, names, sampling, args.raw_dir, include_timeline=True, populate_coordinates=True)
    coordinate_hash = skeleton_split_sha256(x, labels)
    if previous.get('data_source') == 'raw_sgn_coordinates' and coordinate_hash != previous['data_sha256']:
        raise ValueError('Rebuilt test coordinates differ from the completed raw-coordinate A4 run')
    return Split(x, names, labels, sampling['person_slots'], sampling['view_raw_frames'], timeline), windows, coordinate_hash


def run_test(model, split, windows, best_global, source_gate, batch_size, output):
    methods = dict(zero='zero', sampled_linear='sampled_linear', nearest='nearest', linear=gate_key((1., 1.)),
                   fixed_gate=gate_key((0.5, 0.5)), best_global_gate=gate_key(best_global), source_gate=gate_key(source_gate))
    pairs = tuple(dict.fromkeys(((1., 1.), (0.5, 0.5), best_global, source_gate)))
    correctness = {method: [] for method in methods}
    with (output / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'sample_id', 'label', 'seed', 'frames', 'prediction', 'correct'))
        for (seed, frames), (starts, widths) in windows.items():
            print(f'PAPER_TEST_START seed={seed} frames={frames}', flush=True)
            predictions = predict(model, split, starts, widths, pairs, batch_size, full=True)
            for label, method in methods.items():
                picked = predictions[method]
                correct = picked == split.labels
                correctness[label].append(correct)
                writer.writerows((label, name, y, seed, frames, p, int(ok))
                                 for name, y, p, ok in zip(split.names, split.labels, picked, correct))
    return {method: np.stack(rows) for method, rows in correctness.items()}


def write_test_report(output, correctness, subjects, config):
    rows = []
    for method, data in correctness.items():
        scores = 100 * data.mean(axis=1)
        rows.append(dict(method=method, **{f'top1_{n}': float(score) for n, score in zip(FRAME_COUNTS, scores)},
                         occluded_mean=float(scores[1:].mean()), long_gap_mean=float(scores[3:].mean())))
    write_csv(output / 'test_comparison.csv', tuple(rows[0]), rows)
    rng = np.random.default_rng(SAMPLING_SEED)
    effects = []
    comparisons = (('linear', 'sampled_linear'), ('linear', 'nearest'), ('fixed_gate', 'linear'),
                   ('best_global_gate', 'fixed_gate'), ('source_gate', 'best_global_gate'),
                   (config['validation_selected_method'], 'linear'))
    for method, control in comparisons:
        delta = (correctness[method].astype(np.int8) - correctness[control].astype(np.int8))[3:].mean(axis=0)
        lo, hi = clustered_ci(delta, subjects, rng, BOOTSTRAP_DRAWS)
        effects.append(dict(method=method, control=control, long_gap_gain_pp=float(100 * delta.mean()),
                            ci_low_pp=lo, ci_high_pp=hi))
    write_csv(output / 'test_paired_long_gap.csv', tuple(effects[0]), effects)
    lines = ['# NTU60 X-Sub 固定实验', '',
             f"测试遮挡 seed {config['test_mask_seed']}。验证集选定主方法 {config['validation_selected_method']}。", '',
             '| 方法 | 0 帧 | 10 帧 | 20 帧 | 30 帧 | 40 帧 | 50 帧 | 遮挡均值 | 长遮挡均值 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines.extend('| ' + ' | '.join([row['method'], *(f'{row[k]:.3f}' for k in tuple(row)[1:])]) + ' |' for row in rows)
    lines += ['', '| 方法 | 对照 | 30–50 帧增益（百分点） | 95% 配对区间 |', '| --- | --- | ---: | ---: |']
    lines.extend('| {method} | {control} | {long_gap_gain_pp:+.3f} | [{ci_low_pp:+.3f}, {ci_high_pp:+.3f}] |'.format(**row)
                 for row in effects)
    lines += ['', '置信区间按测试被试重采样，条件为固定训练权重和本轮遮挡清单。']
    (output / 'paper_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('prior', 'raw-dir', 'shared-sampling', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1 or not torch.cuda.is_available():
        parser.error('A positive batch size and the AutoDL CUDA environment are required')
    args.raw_dir = args.raw_dir.resolve()
    training = args.prior / 'train-1337'
    checkpoint = training / 'best.pth'
    previous = json.loads((args.prior / 'visible-origin/summary.json').read_text(encoding='utf-8'))
    checkpoint_digest = sha256(checkpoint)
    if (not previous['independent_validation'] or previous['normalization'] != 'visible_origin'
            or checkpoint_digest != previous['checkpoint_sha256']):
        raise ValueError('The completed independent-validation A4 checkpoint is required')

    from model_Mamba import GCN_Mamba

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GCN_Mamba(60, 'NTU', SEG, SimpleNamespace(train=0, batch_size=args.batch_size)).cuda().eval()
    provenance = load_model_weights(model, checkpoint)
    if (provenance['training_seed'] != 1337 or tuple(provenance['validation_subjects'] or ()) != NTU60_VAL_SUBJECTS
            or provenance['epoch'] != 92):
        raise ValueError('This frozen experiment uses the independently selected epoch 92 checkpoint from seed 1337')
    args.output.mkdir(parents=True, exist_ok=False)
    validation, lengths = load_validation(training, args.raw_dir)
    val_sampling = args.output / 'validation_sampling.npz'
    np.savez_compressed(val_sampling, sample_ids=validation.names, labels=validation.labels,
                        person_slots=validation.slots, view_raw_frames=validation.times)
    best_global, source_gate, selected = calibrate(model, validation, lengths, args.batch_size, args.output)
    config = dict(checkpoint_sha256=checkpoint_digest, checkpoint_provenance=provenance, validation_samples=len(lengths),
                  validation_mask_seed=VAL_MASK_SEED, test_mask_seed=TEST_MASK_SEED, views=VIEWS, frames_per_view=SEG,
                  grid=GRID, coefficient_order=['single_anchor', 'double_anchor'], best_global=best_global,
                  source_gate=source_gate, validation_selected_method=selected, primary_frames=LONG_GAPS,
                  normalization='visible_origin', validation_sampling_seed=SAMPLING_SEED,
                  validation_sampling_sha256=sha256(val_sampling),
                  validation_mask_sha256=sha256(args.output / 'validation_mask_manifest.csv'))
    (args.output / 'locked_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(f'PAPER_CONFIG_LOCKED global={best_global} source={source_gate} selected={selected}', flush=True)
    del validation
    test, windows, coordinate_hash = load_test(args, checkpoint, previous)
    correct = run_test(model, test, windows, best_global, source_gate, args.batch_size, args.output)
    subjects = np.array([int(name[9:12]) for name in test.names])
    write_test_report(args.output, correct, subjects, config)
    audit = dict(test_coordinate_sha256=coordinate_hash, test_sampling_sha256=previous['sampling_sha256'],
                 test_mask_sha256=sha256(args.output / 'mask_manifest.csv'), test_samples=len(subjects))
    (args.output / 'test_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(f'PAPER_NTU60_OK seed={TEST_MASK_SEED} samples={len(subjects)} results={args.output}', flush=True)


if __name__ == '__main__':
    main()
