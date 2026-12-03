"""Report paired GCN-Mamba effects with participant-cluster confidence intervals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from frame_occlusion_report import FRAME_COUNTS, write_csv


METHODS = ('A', 'A_interpolation', 'A_interpolation_gated')


def read_run(directory, names):
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if not summary['full_xsub'] or summary['samples'] != len(names):
        raise ValueError(f'{directory}: expected the full official X-Sub test split')
    seeds = summary['mask_seeds']
    keys = [(0, 0)] + [(seed, n) for seed in seeds for n in FRAME_COUNTS[1:]]
    conditions = {condition: i for i, condition in enumerate(keys)}
    correct = np.full((len(keys), len(METHODS), len(names)), -1, dtype=np.int8)
    covered = np.full((len(keys), len(names)), -1, dtype=np.int8)
    indices = {name: i for i, name in enumerate(names)}
    methods = {method: i for i, method in enumerate(METHODS)}
    labels = [int(name[-3:]) - 1 for name in names]
    with (directory / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] not in methods:
                continue
            i = conditions[int(row['seed']), int(row['frames'])]
            j = methods[row['method']]
            k = indices[row['sample_id']]
            y, p, c, origin = (int(row[key]) for key in ('label', 'prediction', 'correct', 'original_origin_occluded'))
            if (labels[k] != y or not 0 <= p < 60 or c != int(y == p) or origin not in (0, 1)
                    or correct[i, j, k] != -1 or covered[i, k] not in (-1, origin)):
                raise ValueError(f'{directory}: inconsistent or duplicate paired prediction for {row["sample_id"]}')
            correct[i, j, k], covered[i, k] = c, origin
    if (correct < 0).any() or (covered < 0).any():
        raise ValueError(f'{directory}: missing paired predictions')
    return summary, keys, correct, covered.astype(bool)


def clustered_ci(effect, subjects, rng, draws):
    """Bootstrap whole participants, retaining all videos and conditions within each draw."""
    clusters, inverse = np.unique(subjects, return_inverse=True)
    counts = np.bincount(inverse)
    totals = np.bincount(inverse, weights=effect)
    if len(clusters) < 2:
        raise ValueError('The bootstrap requires at least two participants')
    indexes = rng.integers(len(clusters), size=(draws, len(clusters)))
    effects = 100 * totals[indexes].sum(axis=1) / counts[indexes].sum(axis=1)
    return np.quantile(effects, (0.025, 0.975)).tolist()


def audit_rows(before, after, affected, conditions):
    rows = []
    for i, (seed, frames) in enumerate(conditions):
        unchanged = ~affected[i]
        if not np.array_equal(before[i, :, unchanged], after[i, :, unchanged]):
            raise ValueError(f'Correctness changed for a visible original reference in {(seed, frames)}')
        for group, mask in (('all', np.ones_like(unchanged)), ('original_origin_occluded', affected[i]),
                            ('original_origin_visible', unchanged)):
            if not mask.any():
                continue
            for method, old, new in zip(METHODS, before[i], after[i]):
                rows.append(dict(mask_seed=seed, frames=frames, group=group, samples=int(mask.sum()), method=method,
                                 before_top1=float(100 * old[mask].mean()), after_top1=float(100 * new[mask].mean()),
                                 change_pp=float(100 * (new[mask] - old[mask]).mean())))
    return rows


def check_shared(first, current):
    keys = ('data_sha256', 'sampling_sha256', 'mask_manifest_sha256', 'mask_seeds', 'views', 'frames_per_view',
            'interpolation_write_strength')
    if any(first[key] != current[key] for key in keys):
        raise ValueError('Results use different data, sampling, windows, or gate settings')


def write_gate_confirmation(output, reference_run, names, subjects, summary, conditions, values, draws):
    previous, keys, old_values, _ = read_run(reference_run, names)
    shared = ('data_sha256', 'sampling_sha256', 'checkpoint_sha256', 'checkpoint_provenance', 'views',
              'frames_per_view', 'interpolation_write_strength', 'normalization', 'independent_validation')
    if (previous['mask_seeds'] != [2026] or summary['mask_seeds'] != [2027, 2028]
            or any(previous[key] != summary[key] for key in shared)
            or not np.array_equal(old_values[0], values[0])):
        raise ValueError('Confirmation needs seed 2026 and seeds 2027/2028 with identical weights, inputs, '
                         'sampling, and clean correctness')

    rows = []
    rng = np.random.default_rng(1337)
    for role, scenarios, predictions, seeds in (('reference', keys, old_values, (2026,)),
                                                  ('confirmation', conditions, values, (2027, 2028))):
        for seed in seeds:
            occluded = predictions[[s == seed for s, _ in scenarios]]
            long = predictions[[s == seed and frames >= 30 for s, frames in scenarios]]
            delta = (long[:, 2] - long[:, 1]).mean(axis=0)
            lo, hi = clustered_ci(delta, subjects, rng, draws)
            rows.append(dict(mask_seed=seed, role=role,
                             interp_long_top1=float(100 * long[:, 1].mean()),
                             gated_long_top1=float(100 * long[:, 2].mean()),
                             long_gap_gain_pp=float(100 * delta.mean()), long_gap_ci_low_pp=lo, long_gap_ci_high_pp=hi,
                             occluded_mean_gain_pp=float(100 * (occluded[:, 2] - occluded[:, 1]).mean())))
    write_csv(output / 'gate_confirmation.csv', tuple(rows[0]), rows)
    lines = ['# 固定权重下的门控复测', '', '2026 为已完成的参照。2027 和 2028 为新增复测。', '',
             '| 遮挡种子 | 插值 30–50 帧 Top-1 | 插值加门控 30–50 帧 Top-1 | 长遮挡增益（百分点） | '
             '95% 区间（百分点） | 五档均值增益（百分点） |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    lines.extend('| {mask_seed} | {interp_long_top1:.3f}% | {gated_long_top1:.3f}% | {long_gap_gain_pp:+.3f} | '
                 '[{long_gap_ci_low_pp:+.3f}, {long_gap_ci_high_pp:+.3f}] | {occluded_mean_gain_pp:+.3f} |'.format(**row)
                 for row in rows)
    lines.extend(['', '区间按测试被试重采样，条件为同一个训练权重和该行的遮挡窗口。'])
    (output / 'gate_confirmation.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report(directories, output, draws, audit_before=None, reference_run=None):
    from data import NTU60_STATS, NTU60_TRAIN_SUBJECTS

    all_names = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    names = [name for name in all_names if int(name[9:12]) not in NTU60_TRAIN_SUBJECTS]
    subjects = np.array([int(name[9:12]) for name in names])
    first, conditions, first_values, first_covered = read_run(directories[0], names)
    rng = np.random.default_rng(1337)
    rows, differences, accuracies, weights = [], [], [], []
    output.mkdir(parents=True, exist_ok=False)
    for i, directory in enumerate(directories):
        summary, keys, values, covered = (read_run(directory, names) if i
                                          else (first, conditions, first_values, first_covered))
        check_shared(first, summary)
        if keys != conditions or not np.array_equal(covered, first_covered):
            raise ValueError(f'{directory}: inconsistent window coverage')
        if summary['normalization'] != 'visible_origin' or (not audit_before and not summary['independent_validation']):
            raise ValueError(f'{directory}: formal results require visible-origin normalization and independent validation')
        train_seed = summary['checkpoint_provenance']['training_seed']
        weights.append(train_seed)
        delta = values[:, 2] - values[:, 1]
        differences.append(delta)
        accuracies.append(100 * values.mean(axis=2))
        for i, (mask_seed, frames) in enumerate(conditions):
            rows.append(dict(training_seed=train_seed, mask_seed=mask_seed, frames=frames,
                             original_top1=float(100 * values[i, 0].mean()),
                             interpolation_top1=float(100 * values[i, 1].mean()),
                             gated_top1=float(100 * values[i, 2].mean()), gate_gain_pp=float(100 * delta[i].mean()),
                             gained_samples=int((delta[i] == 1).sum()), lost_samples=int((delta[i] == -1).sum())))
        if audit_before:
            previous, old_keys, old_values, old_covered = read_run(audit_before, names)
            check_shared(summary, previous)
            if (old_keys != keys or not np.array_equal(old_covered, covered) or previous['normalization'] != 'original_sgn'
                    or previous['checkpoint_sha256'] != summary['checkpoint_sha256']):
                raise ValueError('The origin audit requires the same weights, samples and windows')
            audit = audit_rows(old_values, values, covered, keys)
            write_csv(output / 'normalization_audit.csv', tuple(audit[0]), audit)
    if len(set(weights)) != len(weights):
        raise ValueError('Multiple result directories have the same training seed')
    write_csv(output / 'paired_by_condition.csv', tuple(rows[0]), rows)
    if reference_run:
        write_gate_confirmation(output, reference_run, names, subjects, first, conditions, first_values, draws)

    effects = np.stack(differences)
    scores = np.stack(accuracies)
    long_gap = np.array([frames >= 30 for _, frames in conditions])
    occluded = np.array([frames > 0 for _, frames in conditions])
    report = {}
    for metric, keep in (('long_gap', long_gap), ('occluded_mean', occluded)):
        effects_by_weight = effects[:, keep].mean(axis=1)
        effect = effects_by_weight.mean(axis=0)
        gains = 100 * effects_by_weight.mean(axis=1)
        by_mask = {str(seed): float(100 * effects[:, keep & [s == seed for s, _ in conditions]].mean())
                   for seed in first['mask_seeds']}
        score_by_weight = scores[:, keep].mean(axis=1)
        report[metric] = dict(gain_pp=float(100 * effect.mean()),
                              participant_bootstrap_95_ci_pp=clustered_ci(effect, subjects, rng, draws),
                              training_seed_gains_pp=dict(zip(map(str, weights), gains.tolist())),
                              between_training_seed_sd_pp=float(gains.std(ddof=1)) if len(gains) > 1 else None,
                              mask_seed_gains_pp=by_mask,
                              between_mask_seed_sd_pp=float(np.std(list(by_mask.values()), ddof=1)) if len(by_mask) > 1 else None,
                              method_mean_top1=dict(zip(METHODS, score_by_weight.mean(axis=0).tolist())),
                              method_sd_across_training_seeds=dict(zip(METHODS, score_by_weight.std(axis=0, ddof=1).tolist()))
                              if len(weights) > 1 else None)
    analysis = 'formal_paired_evaluation'
    if audit_before:
        analysis = ('independent_checkpoint_normalization_audit' if first['independent_validation']
                    else 'exploratory_normalization_audit')
    elif reference_run:
        analysis = 'fixed_checkpoint_new_mask_seeds'
    result = dict(analysis=analysis,
                  bootstrap_draws=draws, bootstrap_scope='test participants; conditional on evaluated weights and masks',
                  n_subjects=len(np.unique(subjects)), samples=len(names), primary_metric='long_gap', **report)
    (output / 'paired_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'PAIRED_REPORT_OK seeds={len(weights)} mask_seeds={len(first["mask_seeds"])} {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=5000)
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument('--audit-before', type=Path)
    comparisons.add_argument('--reference-run', type=Path, help='Completed seed 2026 run using the same checkpoint')
    args = parser.parse_args()
    if args.bootstrap < 1000 or ((args.audit_before or args.reference_run) and len(args.runs) != 1):
        parser.error('Require at least 1000 bootstrap draws and one new run for an audit or confirmation')
    report(args.runs, args.output, args.bootstrap, audit_before=args.audit_before, reference_run=args.reference_run)


if __name__ == '__main__':
    main()
