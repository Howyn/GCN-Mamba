"""Verify the training row identities of a CTR-GCN NPZ without copying skeleton data."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data import NTU60_STATS, NTU60_TRAIN_SUBJECTS, load_ntu60_cs_npz, skeleton_split_sha256
from evaluate_frame_occlusion import verified_sgn_sequence
from prepare_ntu60_cs import load_sgn_preprocessing


def candidate_names(labels):
    all_names = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    available = [name for name in all_names if int(name[9:12]) in NTU60_TRAIN_SUBJECTS]
    for order in (sorted(available, key=lambda name: int(name[9:12])), available):
        if np.array_equal(labels, [int(name[-3:]) - 1 for name in order]):
            return np.array(order)
    raise ValueError('The training label order does not match a known CTR-GCN export; cannot verify IDs')


def audit(data_path, raw_dir, output):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    x, y = load_ntu60_cs_npz(data_path, splits=('train',))
    names = candidate_names(y)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.ntu60-train-audit-', dir=output.parent) as tmp:
        scratch = Path(tmp)
        with load_sgn_preprocessing(scratch) as preprocessing:
            for i, name in enumerate(names):
                verified_sgn_sequence(x[i], name, i, raw_dir, preprocessing)
                if (i + 1) % 1000 == 0 or i + 1 == len(names):
                    print(f'TRAIN_ID_AUDIT {i + 1}/{len(names)}', flush=True)
        index = scratch / 'train_ids.npz'
        np.savez_compressed(index, sample_ids=names, train_sha256=skeleton_split_sha256(x, y))
        os.link(index, output)
    print(f'TRAIN_ID_AUDIT_OK samples={len(names)} index={output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.data_path.resolve(), args.raw_dir.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
