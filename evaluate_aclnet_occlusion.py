"""Evaluate the official ACLNet Joint checkpoint with a GCN-Mamba raw-mask CSV."""

import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluate_frame_occlusion import N_TEST, sha256
from frame_occlusion_report import FRAME_COUNTS, write_comparison, write_csv


def read_windows(path):
    windows = defaultdict(dict)
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            count = int(row['nominal_frames'])
            seed = int(row['seed'])
            name = row['sample_id']
            start, width, extent = (int(row[key]) for key in ('start_raw_0based', 'actual_frames', 'raw_length'))
            if (count not in FRAME_COUNTS or (count == 0) != (seed == 0) or seed < 0 or start < 0
                    or extent < 1 or width != min(count, extent, 100) or start + width > min(extent, 100)
                    or name in windows[seed, count]):
                raise ValueError(f'Invalid or duplicate mask window for {name}, seed {seed}, {count} frames')
            windows[seed, count][name] = (int(row['label']), start, width)
    clean = windows[(0, 0)]
    seeds = sorted({seed for seed, _ in windows if seed})
    if (not clean or not seeds or set(windows) != {(0, 0)} | {(s, n) for s in seeds for n in FRAME_COUNTS[1:]}
            or any({name: value[0] for name, value in condition.items()} !=
                   {name: value[0] for name, value in clean.items()} for condition in windows.values())):
        raise ValueError('Mask manifest must have the same labeled sample IDs in every condition')
    return windows, seeds


def pose_key(pose):
    return (np.asarray(pose, dtype=np.float16) + np.float16(0)).tobytes()


def lookup_raw_poses(path):
    poses = defaultdict(list)
    with path.open() as stream:
        total = int(next(stream))
        for frame in range(total):
            for _ in range(int(next(stream))):
                next(stream)
                if int(next(stream)) != 25:
                    raise ValueError(f'{path.name}: expected 25 raw joints')
                xyz = np.array([next(stream).split()[:3] for _ in range(25)], dtype=np.float32)
                key = pose_key(xyz)
                if not poses[key] or poses[key][-1] != frame:
                    poses[key].append(frame)
    return poses


def align_raw_frames(keypoint, poses, name):
    """Verify per-person alignment using original float16 poses and temporal order."""
    grid = np.full(keypoint.shape[:2], -1, dtype=np.int16)
    for person, track in enumerate(keypoint):
        occupied = np.flatnonzero(np.any(track != 0, axis=(1, 2)))
        candidates = [poses.get(pose_key(track[t]), ()) for t in occupied]
        earliest = []
        previous = -1
        for options in candidates:
            offset = bisect_right(options, previous)
            if offset == len(options):
                raise ValueError(f'{name}: ACLNet pose has no exact monotone raw-frame match')
            previous = options[offset]
            earliest.append(previous)
        following = float('inf')
        for first, options in zip(reversed(earliest), reversed(candidates)):
            following = options[bisect_left(options, following) - 1]
            if following != first:
                raise ValueError(f'{name}: ACLNet raw-frame alignment is ambiguous')
        grid[person, occupied] = earliest
    return grid


def native_masked_input(info, pipeline, raw_dir):
    name = Path(info['frame_dir']).stem
    original = info['keypoint']
    grid = align_raw_frames(original, lookup_raw_poses(raw_dir / f'{name}.skeleton'), name)
    norm, feat, sampler, format_input = pipeline[:4]
    positions = [np.flatnonzero(~np.isclose(track, 0).all(axis=(1, 2))) for track in original]
    primary = max(range(len(positions)), key=lambda i: len(positions[i]))
    kept = positions[primary]
    grid = grid[:, kept]
    if primary == 1:
        grid = grid[[1, 0]]
    normalized = feat(norm(dict(info, test_mode=True)))
    if normalized['keypoint'].shape[:2] != grid.shape:
        raise ValueError(f'{name}: raw-frame mapping disagrees with PreNormalize3D')
    time_ids = np.arange(len(kept), dtype=np.float32).reshape(1, -1, 1, 1)
    selected = sampler(dict(keypoint=time_ids, test_mode=True))['keypoint'].astype(int).ravel()
    formatted = format_input(sampler(normalized))['keypoint']
    views, people, frames = formatted.shape[:3]
    aligned = np.full((views, people, frames), -1, dtype=np.int16)
    aligned[:, :len(grid)] = grid[:, selected].reshape(len(grid), views, frames).transpose(1, 0, 2)
    return formatted, aligned


@torch.no_grad()
def predict(model, batch):
    inputs = torch.from_numpy(np.stack(batch)).cuda()
    scores = np.asarray(model(keypoint=inputs, return_loss=False))
    if scores.shape != (len(batch), 60) or not np.isfinite(scores).all():
        raise RuntimeError(f'Unexpected ACLNet scores {scores.shape}')
    return scores.argmax(axis=1)


def evaluate(args, model, dataset, pipeline, windows, seeds):
    by_name = {Path(info['frame_dir']).stem: i for i, info in enumerate(dataset.video_infos)}
    clean = windows[0, 0]
    names = sorted(clean)
    if len(by_name) != len(dataset) or any(name not in by_name for name in names):
        raise ValueError('ACLNet annotations and mask sample IDs disagree')
    if len(names) == N_TEST and set(names) != set(by_name):
        raise ValueError('Full official ACLNet split differs from the mask split')
    if any(clean[name][0] != dataset.video_infos[by_name[name]]['label'] for name in names):
        raise ValueError('ACLNet labels disagree with the shared mask manifest')
    if args.limit:
        names = names[:args.limit]
    labels = np.array([clean[name][0] for name in names])
    predictions = {(0, 0): np.empty(len(names), dtype=int)}
    for i in range(0, len(names), args.batch_size):
        chunk = names[i:i + args.batch_size]
        batch = [dataset[by_name[name]]['keypoint'].numpy() for name in chunk]
        predictions[0, 0][i:i + len(chunk)] = predict(model, batch)
    top1 = float(100 * np.mean(predictions[0, 0] == labels))
    settings = dict(model='ACLNet Joint', samples=len(names), native_clean_top1=top1, official_clean_top1=91.44,
                    config=str(args.config), checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                    mask_manifest_sha256=sha256(args.manifest), annotation=str(args.annotation), views=10,
                    frames_per_view=100, aggregation='mean probabilities')
    (args.output / 'clean.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(f'ACLNET_CLEAN samples={len(names)} top1={top1:.3f} official_joint=91.44', flush=True)
    if args.clean_only:
        return

    for condition in windows:
        if condition != (0, 0):
            predictions[condition] = np.empty(len(names), dtype=int)
    for i in range(0, len(names), args.batch_size):
        chunk = names[i:i + args.batch_size]
        batch, ticks = zip(*(native_masked_input(dataset.video_infos[by_name[name]], pipeline, args.raw_dir)
                             for name in chunk))
        for name, clean_input in zip(chunk, batch):
            if not np.array_equal(clean_input, dataset[by_name[name]]['keypoint'].numpy()):
                raise RuntimeError(f'{name}: patched ACLNet decoder does not reproduce native clean input')
        for condition, mapping in windows.items():
            if condition == (0, 0):
                continue
            masked = []
            for name, sample, times in zip(chunk, batch, ticks):
                _, start, width = mapping[name]
                sample = sample.copy()
                sample[(times >= start) & (times < start + width)] = 0
                masked.append(sample)
            predictions[condition][i:i + len(chunk)] = predict(model, masked)
        if i // args.batch_size % 100 == 0 or i + len(chunk) == len(names):
            print(f'ACLNET_MASKED {i + len(chunk)}/{len(names)}', flush=True)

    metric_rows = [dict(seed=seed, frames=frames, samples=len(names), top1=float(100 * np.mean(pred == labels)))
                   for (seed, frames), pred in predictions.items()]
    for row in metric_rows:
        row['drop_pp'] = top1 - row['top1']
    write_csv(args.output / 'metrics.csv', tuple(metric_rows[0]), metric_rows)
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('sample_id', 'label', 'seed', 'nominal_frames', 'prediction', 'correct'))
        for (seed, frames), pred in predictions.items():
            writer.writerows((name, label, seed, frames, p, int(label == p))
                             for name, label, p in zip(names, labels, pred))
    settings.update(full_xsub=len(names) == N_TEST, mask_seeds=seeds,
                    top1_by_frames={str(n): mean(row['top1'] for row in metric_rows if row['frames'] == n)
                                    for n in FRAME_COUNTS})
    settings['occluded_mean_top1'] = mean(settings['top1_by_frames'][str(n)] for n in FRAME_COUNTS[1:])
    (args.output / 'summary.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    write_comparison(args.output, [settings])
    print(f'ACLNET_OCCLUSION_OK {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'checkpoint', 'annotation', 'manifest', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path)
    parser.add_argument('--clean-only', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1) or (not args.clean_only and not args.raw_dir):
        parser.error('Use a positive batch size and limit; masked evaluation requires --raw-dir')
    if not torch.cuda.is_available():
        parser.exit(1, 'The official ACLNet CUDA environment is required.\n')
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from aclnet.datasets import build_dataset
    from aclnet.models import build_model

    cfg = Config.fromfile(str(args.config))
    test = deepcopy(cfg.data.test)
    expected = ['PreNormalize3D', 'GenSkeFeat', 'UniformSampleDecode', 'FormatGCNInput', 'Collect', 'ToTensor']
    if (test.split != 'xsub_val' or [op.type for op in test.pipeline] != expected
            or test.pipeline[1].feats != ['j'] or test.pipeline[2].clip_len != 100 or test.pipeline[2].num_clips != 10):
        raise ValueError('Expected the official NTU60 X-Sub Joint 10 × 100 ACLNet test config')
    if (cfg.model.get('test_cfg') or {}).get('average_clips', 'prob') != 'prob':
        raise ValueError('Expected official ACLNet probability averaging')
    test.ann_file = str(args.annotation.resolve())
    test.test_mode = True
    dataset = build_dataset(test)
    model = build_model(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
    model = model.cuda().eval()
    windows, seeds = read_windows(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    evaluate(args, model, dataset, dataset.pipeline.transforms, windows, seeds)


if __name__ == '__main__':
    main()
