"""Evaluate the native five-view GCN-Mamba checkpoint on shared raw-frame windows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from data import NTU60_STATS, NTU60_TRAIN_SUBJECTS, NTUDataLoaders, load_ntu60_cs_npz
from frame_occlusion_report import FRAME_COUNTS, write_comparison, write_csv
from main_Mamba import load_model_weights
from prepare_ntu60_cs import load_sgn_preprocessing, read_sgn_sequence


SEG = 20
VIEWS = 5
N_TEST = 16487
FRAME_LIMIT = 100


def sha256(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def test_names(path, labels):
    manifest = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    valid = [name for name in manifest if int(name[9:12]) not in NTU60_TRAIN_SUBJECTS]
    with np.load(path, allow_pickle=False) as archive:
        if 'names_test' in archive.files and len(archive['names_test']) == len(labels):
            return archive['names_test']
    orders = (sorted(valid, key=lambda name: int(name[9:12])), valid)
    for order in orders:
        if np.array_equal(labels, [int(name[-3:]) - 1 for name in order]):
            # Coordinate verification against the named raw files follows below.
            return np.array(order)
    raise ValueError('Unknown X-Sub test row order. Supply an NPZ with verified names_test IDs.')


def native_view_slots(sequence, rng):
    """Use the native frame-major person expansion, segment draws and short-clip padding."""
    occupied = np.flatnonzero(np.any(sequence.reshape(-1, 75) != 0, axis=1))
    if not len(occupied):
        raise ValueError('Cannot sample an empty clean sequence')
    slots = np.full(max(len(occupied), SEG), -1, dtype=np.int16)
    slots[:len(occupied)] = occupied
    duration = len(slots) // SEG
    starts = np.arange(SEG) * duration
    return np.stack([slots[starts + rng.randint(duration, size=SEG)] for _ in range(VIEWS)])


def verified_sgn_sequence(sequence, name, index, raw_dir, preprocessing, capture_tracks=False, capture_origin=False):
    decoded = read_sgn_sequence(raw_dir, name, preprocessing, capture_tracks=capture_tracks,
                                capture_origin=capture_origin)
    joints, frames = decoded[:2]
    n, channels = joints.shape
    if (n > len(sequence) or n != len(frames) or np.any(sequence[n:])
            or np.any(sequence[:n, channels:])
            or not np.allclose(sequence[:n, :channels], joints, rtol=0, atol=1e-6)):
        raise ValueError(f'{name}: SGN regeneration disagrees with NPZ test row {index}; '
                         'sample identity and raw timeline cannot be verified')
    return decoded


def build_sampling(x, y, names, raw_dir, sampling_seed, digest):
    rng = np.random.RandomState(sampling_seed)
    slots = np.empty((len(y), VIEWS, SEG), dtype=np.int16)
    raw_views = np.full(slots.shape, -1, dtype=np.int16)
    observed = np.full((len(y), 2 * x.shape[1]), -1, dtype=np.int16)
    with TemporaryDirectory(prefix='gcn-mamba-raw-') as tmp:
        with load_sgn_preprocessing(Path(tmp)) as preprocessing:
            for i, name in enumerate(names):
                joints, frames = verified_sgn_sequence(x[i], name, i, raw_dir, preprocessing)
                n = len(joints)
                slots[i] = native_view_slots(x[i], rng)
                valid = slots[i] >= 0
                times = frames.reshape(-1)[slots[i, valid]]
                if np.any(times < 0):
                    raise ValueError(f'{name}: a sampled person token has no original acquisition frame')
                raw_views[i, valid] = times
                present = np.any(x[i, :n].reshape(n, 2, 75) != 0, axis=2)
                raw_observed = np.unique(frames[present])
                if np.any(raw_observed < 0):
                    raise ValueError(f'{name}: a clean person token has no original acquisition frame')
                observed[i, :len(raw_observed)] = raw_observed
                if (i + 1) % 1000 == 0 or i + 1 == len(y):
                    print(f'RAW_FRAME_MAP {i + 1}/{len(y)}', flush=True)
    return dict(sample_ids=names, labels=y, data_sha256=np.array(digest), sampling_seed=np.array(sampling_seed),
                person_slots=slots, observed_raw_frames=observed, view_raw_frames=raw_views)


def mask_windows(names, lengths, count, seed):
    widths = np.minimum(np.minimum(lengths, FRAME_LIMIT), count)
    starts = np.zeros(len(names), dtype=int)
    if count:
        for i, name in enumerate(names):
            key = hashlib.blake2b(f'{seed}:{count}:{name}'.encode(), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(key, 'little'))
            starts[i] = rng.integers(min(int(lengths[i]), FRAME_LIMIT) - int(widths[i]) + 1)
    return starts, widths


def apply_windows(frame_ids, starts, widths):
    shape = (len(starts),) + (1,) * (frame_ids.ndim - 1)
    return (frame_ids >= starts.reshape(shape)) & (frame_ids < (starts + widths).reshape(shape))


def input_views(x, slots, missing):
    expanded = x.reshape(len(x), -1, 75)
    batch = expanded[np.arange(len(x))[:, None, None], np.maximum(slots, 0)].copy()
    batch[(slots == -1) | missing] = 0
    return batch


@torch.inference_mode()
def run_condition(model, x, y, slots, missing, batch_size, verify_seed=None):
    predictions = np.empty(len(y), dtype=np.int64)
    if verify_seed is not None:
        np.random.seed(verify_seed)
        native = NTUDataLoaders.__new__(NTUDataLoaders)
        native.dataset, native.seg = 'NTU', SEG
    for start in range(0, len(y), batch_size):
        selection = slice(start, start + batch_size)
        batch = input_views(x[selection], slots[selection], missing[selection])
        inputs = torch.from_numpy(batch.reshape(-1, SEG, 75))
        if verify_seed is not None:
            native_inputs, labels = native.collate_fn_fix_test(list(zip(x[selection], y[selection])))
            if not torch.equal(inputs, native_inputs) or not np.array_equal(labels.numpy(), y[selection]):
                raise RuntimeError(f'0-frame test is different from native collate at row {start}')
        scores = model(inputs.cuda()).reshape(len(batch), VIEWS, 60).mean(dim=1)
        if not torch.isfinite(scores).all():
            raise RuntimeError(f'Non-finite prediction at row {start}')
        if verify_seed is not None and start == 0:
            native_scores = model(native_inputs.cuda()).reshape(len(batch), VIEWS, 60).mean(dim=1)
            torch.testing.assert_close(scores, native_scores)
        predictions[selection] = scores.topk(1, dim=1).indices.cpu().numpy().ravel()
    return predictions


def evaluate(args, x, y, sampling):
    from importlib.metadata import version
    from model_Mamba import GCN_Mamba

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GCN_Mamba(60, 'NTU', SEG, SimpleNamespace(train=0, batch_size=args.batch_size)).cuda().eval()
    load_model_weights(model, args.checkpoint)
    names = sampling['sample_ids']
    raw_views = sampling['view_raw_frames']
    observed = sampling['observed_raw_frames']
    lengths = observed.max(axis=1) + 1
    metrics = []
    with (args.output / 'mask_manifest.csv').open('w', newline='', encoding='utf-8') as masks, \
         (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as preds:
        manifest = csv.writer(masks)
        writer = csv.writer(preds)
        manifest.writerow(('sample_id', 'label', 'seed', 'nominal_frames', 'raw_length', 'start_raw_0based',
                           'actual_frames', 'clean_frames_covered', 'sampled_unique_raw_frames',
                           'sampled_tokens_per_view', 'truncated'))
        writer.writerow(('sample_id', 'label', 'seed', 'nominal_frames', 'prediction', 'correct'))
        conditions = [(0, 0)] + [(seed, count) for seed in args.mask_seeds for count in FRAME_COUNTS[1:]]
        for seed, count in conditions:
            starts, widths = mask_windows(names, lengths, count, seed)
            missing = apply_windows(raw_views, starts, widths)
            covered = apply_windows(observed, starts, widths).sum(axis=1)
            per_view = missing.sum(axis=2)
            unique = np.array([len(np.unique(frames[mask])) for frames, mask in zip(raw_views, missing)])
            prediction = run_condition(model, x, y, sampling['person_slots'], missing, args.batch_size,
                                       verify_seed=args.sampling_seed if count == 0 else None)
            correct = prediction == y
            top1 = 100 * float(correct.mean())
            if count == 0:
                clean_top1 = top1
                print(f'NATIVE_PARITY_OK samples={len(y)} top1={top1:.3f}', flush=True)
            metrics.append(dict(seed=seed, frames=count, samples=len(y), top1=top1, drop_pp=clean_top1-top1,
                                mean_actual_frames=float(widths.mean()), truncated_samples=int((widths < count).sum()),
                                mean_clean_frames_covered=float(covered.mean()),
                                mean_sampled_unique_frames=float(unique.mean()),
                                mean_sampled_tokens=float(per_view.sum(axis=1).mean()),
                                samples_with_sampled_gap=int((unique > 0).sum())))
            for i, name in enumerate(names):
                manifest.writerow((name, y[i], seed, count, lengths[i], starts[i], widths[i], covered[i], unique[i],
                                   '|'.join(map(str, per_view[i])), int(widths[i] < count)))
                writer.writerow((name, y[i], seed, count, prediction[i], int(correct[i])))
            print(f'OCCLUSION seed={seed} frames={count} top1={top1:.3f} '
                  f'drop_pp={clean_top1-top1:.3f} truncated={metrics[-1]["truncated_samples"]}', flush=True)
    write_csv(args.output / 'metrics.csv', tuple(metrics[0]), metrics)
    top1_by_frames = {str(count): mean(row['top1'] for row in metrics if row['frames'] == count)
                      for count in FRAME_COUNTS}
    summary = dict(model='GCN-Mamba', full_xsub=len(y) == N_TEST, samples=len(y), frames_per_view=SEG, views=VIEWS,
                   speed='adjacent sampled person tokens, zero at first position, fused with position embeddings',
                   aggregation='mean logits', precision='fp32, TF32 disabled',
                   clean_parity='exact native CPU inputs throughout, matching re-run GPU logits on first batch',
                   mask_rule='uniform raw start within the first min(100, last observed raw frame + 1) frames',
                   sampling_seed=args.sampling_seed, mask_seeds=args.mask_seeds, top1_by_frames=top1_by_frames,
                   occluded_mean_top1=mean(top1_by_frames[str(n)] for n in FRAME_COUNTS[1:]),
                   occluded_mean_by_seed={str(seed): mean(row['top1'] for row in metrics if row['seed'] == seed)
                                          for seed in args.mask_seeds},
                   data_path=str(args.data_path), data_sha256=str(sampling['data_sha256']),
                   mask_manifest_sha256=sha256(args.output / 'mask_manifest.csv'),
                   checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                   gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                   mamba_ssm_version=version('mamba-ssm'), causal_conv1d_version=version('causal-conv1d'))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    write_comparison(args.output, [summary])
    print(f'OCCLUSION_OK {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--raw-dir', type=Path)
    source.add_argument('--sampling', type=Path, help='Reuse sampling.npz from an earlier run')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mask-seeds', type=int, nargs='+', default=[2026])
    parser.add_argument('--sampling-seed', type=int, default=1337)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int, help='Smoke check with the first N test samples')
    args = parser.parse_args()
    if (args.batch_size < 1 or (args.limit is not None and not 0 < args.limit <= N_TEST)
            or not 0 <= args.sampling_seed < 2**32 or any(seed < 1 for seed in args.mask_seeds)
            or len(set(args.mask_seeds)) != len(args.mask_seeds)):
        parser.error('Require positive batch size and unique positive mask seeds, plus valid limit and sampling seed')
    if not torch.cuda.is_available():
        parser.exit(1, 'CUDA and the working AutoDL Mamba environment are required for evaluation.\n')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    args.output.mkdir(parents=True, exist_ok=False)
    x, y = load_ntu60_cs_npz(args.data_path, splits=('test',))
    names = test_names(args.data_path, y)
    if args.limit:
        x, y, names = x[:args.limit], y[:args.limit], names[:args.limit]
    digest = sha256(args.data_path)
    if args.sampling:
        with np.load(args.sampling, allow_pickle=False) as archive:
            sampling = dict(archive)
        if (str(sampling['data_sha256']) != digest or int(sampling['sampling_seed']) != args.sampling_seed
                or not np.array_equal(sampling['sample_ids'], names) or not np.array_equal(sampling['labels'], y)):
            raise ValueError('Sampling manifest does not match data, sample IDs, labels or sampling seed')
    else:
        sampling = build_sampling(x, y, names, args.raw_dir.resolve(), args.sampling_seed, digest)
    np.savez_compressed(args.output / 'sampling.npz', **sampling)
    evaluate(args, x, y, sampling)


if __name__ == '__main__':
    main()
