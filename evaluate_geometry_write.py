"""Evaluate the clean-trained geometry-conditioned scan on the locked paper masks."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from calibrate_paper_ntu60 import BOOTSTRAP_DRAWS, SAMPLING_SEED, TEST_MASK_SEED, load_test
from data import NTU60_VAL_SUBJECTS
from evaluate_frame_occlusion import N_TEST, SEG, VIEWS, apply_windows, input_views, sha256
from frame_occlusion_report import FRAME_COUNTS, write_csv
from main_Mamba import load_model_weights
from report_formal_ntu60 import clustered_ci
from state_ablation import interpolated_views, prepare_scan, recenter_visible_poses, source_gated_write_scan


METHODS = ('linear', 'source_gate', 'geometry_write', 'geometry_unit')


def make_model(checkpoint, geometry_write=False):
    from model_Mamba import GCN_Mamba

    model = GCN_Mamba(60, 'NTU', SEG, SimpleNamespace(geometry_write=geometry_write)).cuda().eval()
    provenance = load_model_weights(model, checkpoint)
    if provenance['training_seed'] != 1337 or tuple(provenance['validation_subjects'] or ()) != NTU60_VAL_SUBJECTS:
        raise ValueError(f'{checkpoint}: expected seed 1337 with the independently held-out validation subjects')
    return model, provenance


def smoke():
    from geometry_write import GeometryWrite
    from model_Mamba import GCN_Mamba
    from state_ablation import run_scan

    torch.manual_seed(1337)
    model = GCN_Mamba(60, 'NTU', SEG, SimpleNamespace(geometry_write=True)).cuda().eval()
    pose = torch.randn(2, 1, 25, 3, device='cuda').expand(-1, SEG, -1, -1).clone()
    pose[:, 5, 7] *= 0.25
    pose[:, -1] = 0.
    coordinates = pose.flatten(2)
    module = model.geometry_write
    assert isinstance(module, GeometryWrite)
    reference = torch.ones_like(coordinates[:, :, 0], dtype=torch.bool)
    reference[:, 5] = False
    weights = module.strengths(coordinates, reference)
    torch.testing.assert_close(weights[:, :5], torch.ones_like(weights[:, :5]))
    if not ((weights[:, 5, 7] < 1).all() and (weights[:, -1] == 0).all()):
        raise RuntimeError('Unexpected weights for altered geometry or padding')
    shifted = pose.clone()
    shifted[:, :-1] += 4.
    torch.testing.assert_close(weights, module.strengths(shifted.flatten(2), reference), atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        tokens, _ = model.encode_tokens(coordinates)
        torch.testing.assert_close(run_scan(model.mamba, *prepare_scan(model.mamba, tokens)),
                                   model.mamba(tokens), atol=3e-4, rtol=3e-4)
    model(coordinates, reference).square().mean().backward()
    for name, parameter in (('gate', module.raw_rate), ('backbone', model.mamba.x_proj.weight)):
        grad = parameter.grad
        if grad is None or not torch.isfinite(grad).all() or not torch.any(grad != 0):
            raise RuntimeError(f'CUDA gradients did not reach {name}')
    print('GEOMETRY_CUDA_SMOKE_OK unit_scan=true geometry=true gate_grad=true backbone_grad=true', flush=True)


@torch.inference_mode()
def predict_condition(baseline, variant, split, starts, widths, fixed, batch_size):
    outputs = {method: np.empty(len(split.names), dtype=np.int16) for method in METHODS}
    observed_weight, repaired_weight = [], []
    frames, tracks, origins = split.timeline
    for begin in range(0, len(split.names), batch_size):
        take = slice(begin, begin + batch_size)
        starts_b, widths_b = starts[take], widths[take]
        visible = recenter_visible_poses(split.x[take], frames[take], origins[take], starts_b, widths_b)
        slots = split.slots[take]
        missing = apply_windows(split.times[take], starts_b, widths_b)
        zero = input_views(visible, slots, missing)
        repaired, sources = interpolated_views(zero, visible, slots, missing, frames[take], tracks[take],
                                               starts_b, widths_b, distinguish_sources=True)
        coords = torch.from_numpy(repaired.reshape(-1, SEG, 75)).cuda()
        reference = torch.from_numpy(((slots >= 0) & ~missing).reshape(-1, SEG)).cuda()
        tokens, temporal = baseline.encode_tokens(coords)
        native = baseline.classify_tokens(baseline.mamba(tokens), temporal)
        fixed_score = native
        if sources.any():
            source_tensor = torch.from_numpy(sources.reshape(-1, SEG)).cuda().repeat(1, 25)
            scan = prepare_scan(baseline.mamba, tokens)
            scanned = source_gated_write_scan(baseline.mamba, scan, source_tensor, tokens.new_tensor((1., *fixed)))
            fixed_score = baseline.classify_tokens(scanned, temporal)
        tokens, temporal = variant.encode_tokens(coords)
        unit = variant.classify_tokens(variant.mamba(tokens), temporal)
        strengths = variant.geometry_write.strengths(coords, reference)
        scanned = variant.geometry_write.scan(variant.mamba, tokens, strengths)
        geometry = variant.classify_tokens(scanned, temporal)
        weights = strengths.mean(dim=-1).cpu().numpy().reshape(slots.shape)
        observed_weight.append(weights[(slots >= 0) & ~missing])
        repaired_weight.append(weights[sources != 0])
        for method, scores in zip(METHODS, (native, fixed_score, geometry, unit)):
            scores = scores.reshape(len(starts_b), VIEWS, 60).mean(dim=1)
            if not torch.isfinite(scores).all():
                raise RuntimeError(f'Non-finite {method} scores starting at row {begin}')
            outputs[method][take] = scores.argmax(dim=-1).cpu().numpy()
    observed, repaired = np.concatenate(observed_weight), np.concatenate(repaired_weight)
    stats = dict(observed_positions=len(observed), mean_observed_write=float(observed.mean()) if observed.size else None,
                 repaired_positions=len(repaired), mean_repaired_write=float(repaired.mean()) if repaired.size else None)
    return outputs, stats


def summarize(output, correct, names, write_stats):
    scores = {method: 100 * values.mean(axis=1) for method, values in correct.items()}
    rows = [dict(method=method, **{f'top1_{n}': float(v) for n, v in zip(FRAME_COUNTS, top1)},
                 occluded_mean=float(top1[1:].mean()), long_gap_mean=float(top1[3:].mean()))
            for method, top1 in scores.items()]
    write_csv(output / 'test_comparison.csv', tuple(rows[0]), rows)
    write_csv(output / 'write_strengths.csv', tuple(write_stats[0]), write_stats)
    subjects = np.array([int(name[9:12]) for name in names])
    effects = []
    rng = np.random.default_rng(SAMPLING_SEED)
    for control in ('linear', 'source_gate', 'geometry_unit'):
        delta = correct['geometry_write'].astype(np.int8) - correct[control].astype(np.int8)
        long = delta[3:].mean(axis=0)
        lo, hi = clustered_ci(long, subjects, rng, BOOTSTRAP_DRAWS)
        effects.append(dict(control=control, clean_gain_pp=float(100 * delta[0].mean()),
                            occluded_gain_pp=float(100 * delta[1:].mean()),
                            long_gap_gain_pp=float(100 * long.mean()), ci_low_pp=lo, ci_high_pp=hi))
    write_csv(output / 'test_paired.csv', tuple(effects[0]), effects)
    lines = ['# NTU60 X-Sub 几何一致性状态写入', '',
             f'测试遮挡 seed {TEST_MASK_SEED}，{len(names)} 个片段，精度为 Top-1 (%)。', '',
             '| 方法 | 0 帧 | 10 帧 | 20 帧 | 30 帧 | 40 帧 | 50 帧 | 五档均值 | 长遮挡均值 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    lines.extend('| ' + ' | '.join([row['method'], *(f'{row[k]:.3f}' for k in tuple(row)[1:])]) + ' |' for row in rows)
    lines += ['', '| geometry_write 的对照 | 干净增益 | 五档增益 | 30–50 帧增益 | 95% 配对区间 |',
              '| --- | ---: | ---: | ---: | ---: |']
    lines.extend(('| {control} | {clean_gain_pp:+.3f} | {occluded_gain_pp:+.3f} | '
                  '{long_gap_gain_pp:+.3f} | [{ci_low_pp:+.3f}, {ci_high_pp:+.3f}] |').format(**r)
                 for r in effects)
    lines += ['', '增益单位为百分点。配对区间按测试被试整群重采样。',
              'geometry_unit 使用相同的新权重，将全部写入系数设为 1。']
    (output / 'geometry_write_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('prior', 'paper-results', 'shared-sampling', 'raw-dir', 'checkpoint', 'output'):
        parser.add_argument('--' + option, type=Path)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA with mamba_ssm and causal_conv1d is required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.smoke:
        smoke()
        return
    if args.batch_size < 1 or any(getattr(args, name) is None for name in (
            'prior', 'paper_results', 'shared_sampling', 'raw_dir', 'checkpoint', 'output')):
        parser.error('Evaluation requires all six paths and a positive batch size')
    args.raw_dir = args.raw_dir.resolve()
    old_checkpoint = args.prior / 'train-1337' / 'best.pth'
    audit = json.loads((args.prior / 'visible-origin' / 'summary.json').read_text(encoding='utf-8'))
    paper = json.loads((args.paper_results / 'locked_config.json').read_text(encoding='utf-8'))
    old_test = json.loads((args.paper_results / 'test_audit.json').read_text(encoding='utf-8'))
    if (not audit.get('independent_validation') or paper['test_mask_seed'] != TEST_MASK_SEED
            or audit['normalization'] != 'visible_origin' or paper['normalization'] != 'visible_origin'
            or sha256(old_checkpoint) != paper['checkpoint_sha256']
            or paper['checkpoint_sha256'] != audit['checkpoint_sha256']):
        raise ValueError('Expected the same checkpoint and visible-origin protocol as the locked paper run')
    baseline, _ = make_model(old_checkpoint)
    variant, provenance = make_model(args.checkpoint, geometry_write=True)
    args.output.mkdir(parents=True, exist_ok=False)
    split, windows, coordinate_hash = load_test(args, old_checkpoint, audit)
    if (coordinate_hash != old_test['test_coordinate_sha256']
            or sha256(args.shared_sampling / 'sampling.npz') != old_test['test_sampling_sha256']
            or sha256(args.output / 'mask_manifest.csv') != old_test['test_mask_sha256']):
        raise ValueError('Evaluation does not match the locked paper coordinates, sampling and masks')
    correct = {method: [] for method in METHODS}
    stats = []
    with (args.output / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'sample_id', 'label', 'seed', 'frames', 'prediction', 'correct'))
        for (seed, frames), (starts, widths) in windows.items():
            print(f'GEOMETRY_TEST_START seed={seed} frames={frames} samples={len(split.names)}', flush=True)
            result, weights = predict_condition(baseline, variant, split, starts, widths,
                                                paper['source_gate'], args.batch_size)
            stats.append(dict(frames=frames, **weights))
            for method, predictions in result.items():
                ok = predictions == split.labels
                correct[method].append(ok)
                print(f'GEOMETRY_TEST frames={frames} method={method} top1={100 * ok.mean():.3f}', flush=True)
                writer.writerows((method, name, label, seed, frames, pred, int(hit))
                                 for name, label, pred, hit in zip(split.names, split.labels, predictions, ok))
    summarize(args.output, {m: np.stack(items) for m, items in correct.items()}, split.names, stats)
    config = dict(model_checkpoint_sha256=sha256(args.checkpoint), model_checkpoint_provenance=provenance,
                  baseline_checkpoint_sha256=paper['checkpoint_sha256'], test_seed=TEST_MASK_SEED,
                  test_mask_sha256=old_test['test_mask_sha256'], test_coordinate_sha256=coordinate_hash,
                  sampling_sha256=old_test['test_sampling_sha256'],
                  per_joint_rate=torch.nn.functional.softplus(variant.geometry_write.raw_rate).detach().cpu().tolist())
    (args.output / 'test_audit.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(f'GEOMETRY_WRITE_OK seed={TEST_MASK_SEED} samples={N_TEST} results={args.output}', flush=True)


if __name__ == '__main__':
    main()
