"""Audit data and run short CUDA acceptance checks for NTU60 X-Sub."""

import argparse
import importlib
import math
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from data import NTUDataLoaders, load_ntu60_cs_npz
from main_Mamba import LabelSmoothingLoss, load_model_weights, train_batch


def smoke(args, loaders, model, criterion, optimizer):
    inputs, target = next(iter(loaders.get_train_loader(args.batch_size, args.workers)))
    if inputs.shape != (args.batch_size, 20, 75) or target.shape != (args.batch_size,):
        raise RuntimeError(f'Unexpected training batch shapes: {inputs.shape}, {target.shape}')

    scan_weight = model.mamba.in_proj.weight
    before = scan_weight.detach().clone()
    loss, _ = train_batch(inputs, target, model, criterion, optimizer)
    if (not math.isfinite(loss) or scan_weight.grad is None or not scan_weight.grad.isfinite().all()
            or torch.equal(before, scan_weight)):
        raise RuntimeError('Training step did not produce a finite Mamba gradient and parameter update')

    with torch.no_grad():
        model.eval()
        # Exercise the same five-view path as upstream using a different batch size.
        clips, labels = next(iter(loaders.get_test_loader(1, args.workers)))
        if clips.shape != (5, 20, 75) or labels.shape != (1,):
            raise RuntimeError(f'Unexpected five-view batch shapes: {clips.shape}, {labels.shape}')
        clips = clips.cuda()
        logits = model(clips)
        if logits.shape != (5, 60) or not logits.isfinite().all():
            raise RuntimeError('Expected finite [5, 60] test logits')

        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with args.checkpoint.open('xb') as stream:
            torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict()}, stream)
        restored = type(model)(60, 'NTU', 20, args).cuda().eval()
        load_model_weights(restored, args.checkpoint)
        torch.testing.assert_close(restored(clips), logits)
    print(f'SMOKE_OK train_shape={tuple(inputs.shape)} test_shape={tuple(clips.shape)} '
          f'logits_shape={tuple(logits.shape)} loss={loss:.6f} '
          f'mamba_updated=true checkpoint={args.checkpoint}')


def benchmark(args, loaders, model, criterion, optimizer):
    loader = loaders.get_train_loader(args.batch_size, args.workers)
    if len(loader) < args.warmup + args.batches:
        raise ValueError(f'Need {args.warmup + args.batches} batches, loader provides {len(loader)}')
    batches = iter(loader)
    model.train()
    for _ in range(args.warmup):
        inputs, target = next(batches)
        train_batch(inputs, target, model, criterion, optimizer)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    start = time.perf_counter()
    for _ in range(args.batches):
        inputs, target = next(batches)
        loss, _ = train_batch(inputs, target, model, criterion, optimizer)
        losses.append(loss)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not all(map(math.isfinite, losses)):
        raise RuntimeError('Non-finite loss during benchmark')

    seconds_per_batch = seconds / args.batches
    print(f'BENCH_OK warmup={args.warmup} batches={args.batches} seconds={seconds:.3f} '
          f'ms_per_batch={1000 * seconds_per_batch:.2f} '
          f'samples_per_s={args.batch_size / seconds_per_batch:.2f} '
          f'peak_allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.1f} '
          f'peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.1f} '
          f'train_batches_per_epoch={len(loader)} '
          f'train_only_hours_160_epochs={160 * len(loader) * seconds_per_batch / 3600:.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('audit', 'smoke', 'bench'))
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, help='New output path for smoke')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--batches', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1337)
    args = parser.parse_args()
    if args.mode == 'audit':
        load_ntu60_cs_npz(args.data_path, audit=True)
        print('DATA_OK')
        return
    if args.batch_size is None:
        args.batch_size = 2 if args.mode == 'smoke' else 64
    if args.batch_size < 1 or args.workers < 0 or args.warmup < 1 or args.batches < 1:
        parser.error('batch size, warmup, and batches must be positive, and workers nonnegative')
    if args.mode == 'smoke' and (args.checkpoint is None or args.checkpoint.exists()):
        parser.error('smoke requires a new --checkpoint path')
    if not torch.cuda.is_available():
        raise SystemExit('PyTorch cannot see CUDA. Run smoke and bench in the AutoDL CUDA environment.')

    importlib.import_module('causal_conv1d')  # Check the extension before loading data.
    from model_Mamba import GCN_Mamba

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GCN_Mamba(60, 'NTU', 20, args).cuda()
    criterion = LabelSmoothingLoss(60, smoothing=0.1).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    mamba_module = importlib.import_module(type(model.mamba).__module__)
    fast_path = model.mamba.use_fast_path and getattr(mamba_module, 'causal_conv1d_fn', None) is not None
    print(f'RUN gpu={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} '
          f'mamba_ssm={version("mamba-ssm")} causal_conv1d={version("causal-conv1d")} '
          f'mamba_fast_path_eligible={str(fast_path).lower()} '
          f'precision=fp32 tf32=false batch_size={args.batch_size} workers={args.workers} '
          f'frames=20 parameters={sum(p.numel() for p in model.parameters())}', flush=True)

    start = time.perf_counter()
    loaders = NTUDataLoaders('NTU', 0, seg=20, data_path=args.data_path)
    print(f'DATA train={loaders.get_train_size()} test={loaders.get_test_size()} '
          f'load_seconds={time.perf_counter() - start:.3f}', flush=True)
    if args.mode == 'smoke':
        smoke(args, loaders, model, criterion, optimizer)
    else:
        benchmark(args, loaders, model, criterion, optimizer)


if __name__ == '__main__':
    main()
