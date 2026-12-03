"""Build a filtered NTU60 X-Sub NPZ from raw skeletons using the SGN preprocessing."""

import argparse
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import zipfile

import numpy as np

from data import NTU60_STATS, NTU60_TRAIN_SUBJECTS


@contextmanager
def load_sgn_preprocessing(scratch):
    directory = NTU60_STATS.parent
    original = Path.cwd()
    os.chdir(scratch)
    try:
        raw = runpy.run_path(str(directory / 'get_raw_skes_data.py'))
        denoise = runpy.run_path(str(directory / 'get_raw_denoised_data.py'))
        transform = runpy.run_path(str(directory / 'seq_transformation.py'))
        yield raw['get_raw_bodies_data'], denoise, transform['seq_translation']
    finally:
        for logger in logging.Logger.manager.loggerDict.values():
            if isinstance(logger, logging.Logger):
                for handler in logger.handlers[:]:
                    if (isinstance(handler, logging.FileHandler)
                            and Path(handler.baseFilename).is_relative_to(scratch)):
                        logger.removeHandler(handler)
                        handler.close()
        os.chdir(original)


def read_sgn_sequence(raw_dir, name, preprocessing, capture_tracks=False, capture_origin=False):
    read, denoise, translate = preprocessing
    logger = logging.getLogger('prepare_ntu60_raw_frames')
    raw = read(raw_dir, name, {}, logger, verbose=False, capture_frames=True)
    if len(raw['data']) == 1:
        actor = next(iter(raw['data'].values()))
        joints, _ = denoise['get_one_actor_points'](actor, raw['num_frames'])
        frames = np.full((len(joints), 2), -1, dtype=np.int16)
        start, end = actor['interval'][0], actor['interval'][-1]
        frames[start:end + 1, 0] = actor['raw_frames']
        if capture_tracks:
            track_ids = np.full_like(frames, -1)
            track_ids[start:end + 1, 0] = actor['track_index']
    else:
        joints, colors, frames, *tracks = denoise['get_two_actors_points'](
            raw, write_actor_info=False, capture_frames=True, capture_tracks=capture_tracks)
        keep = joints.sum(axis=1) != 0
        frames = frames[keep]
        if capture_tracks:
            track_ids = tracks[0][keep]
        joints, _ = denoise['remove_missing_frames'](name, joints, colors)
    first_actor = np.any(joints[:, :75], axis=1)
    if not first_actor.any():
        raise ValueError(f'{name}: no first actor after SGN preprocessing')
    if capture_origin:
        origin_frame = int(frames[first_actor.argmax(), 0])
        if origin_frame < 0:
            raise ValueError(f'{name}: SGN origin lacks an original frame ID')
    translated = translate([joints])[0]
    result = (translated, frames, track_ids) if capture_tracks else (translated, frames)
    return (*result, origin_frame) if capture_origin else result


def fill_skeleton_row(row, joints, name):
    frames, channels = joints.shape
    if (not 0 < frames <= len(row) or channels not in (75, 150)
            or not np.isfinite(joints).all() or not np.any(joints)):
        raise ValueError(f'{name}: unusable skeleton after SGN preprocessing, shape={joints.shape}')
    row.fill(0)
    row[:frames, :channels] = joints


def load_raw_training_split(raw_dir):
    """Decode only the official training samples into one in-memory array."""
    raw_dir = Path(raw_dir).resolve()
    all_names = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    names = np.array([name for name in sorted(all_names, key=lambda value: int(value[9:12]))
                      if int(name[9:12]) in NTU60_TRAIN_SUBJECTS])
    labels = np.array([int(name[-3:]) - 1 for name in names])
    coordinates = np.empty((len(names), 300, 150), dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix='ntu60-train-ram-') as temp:
        with load_sgn_preprocessing(Path(temp)) as preprocessing:
            for i, name in enumerate(names):
                joints, _ = read_sgn_sequence(raw_dir, name, preprocessing)
                fill_skeleton_row(coordinates[i], joints, name)
                if (i + 1) % 1000 == 0 or i + 1 == len(names):
                    print(f'RAW_TRAIN_LOAD {i + 1}/{len(names)}', flush=True)
    return coordinates, labels, names


def write_split(archive, split, names, raw_dir, preprocessing):
    dtype = np.dtype('<f4')
    row = np.zeros((300, 150), dtype=dtype)
    with archive.open(f'x_{split}.npy', 'w', force_zip64=True) as target:
        np.lib.format.write_array_header_1_0(target, dict(
            descr=dtype.str, fortran_order=False, shape=(len(names), *row.shape)))
        for index, name in enumerate(names, start=1):
            joints, _ = read_sgn_sequence(raw_dir, name, preprocessing)
            fill_skeleton_row(row, joints, name)
            target.write(row.tobytes())
            if index == len(names) or index % 1000 == 0:
                print(f'PREPARE {split} {index}/{len(names)}', flush=True)
    labels = np.array([int(name[-3:]) - 1 for name in names])
    for key, value in ((f'y_{split}', np.eye(60, dtype=np.uint8)[labels]),
                       (f'names_{split}', np.asarray(names))):
        with archive.open(key + '.npy', 'w') as target:
            np.save(target, value, allow_pickle=False)


def prepare(raw_dir, output, train_only=False):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    names = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
    train = [name for name in names if int(name[9:12]) in NTU60_TRAIN_SUBJECTS]
    test = [] if train_only else [name for name in names if int(name[9:12]) not in NTU60_TRAIN_SUBJECTS]
    available = {path.stem for path in raw_dir.glob('*.skeleton')}
    missing = sorted(set(train + test) - available)
    if missing:
        raise FileNotFoundError(f'{raw_dir}: missing {len(missing)} required raw skeleton files, e.g. {missing[:3]}')
    print(f'PREPARE raw={raw_dir} train={len(train)} test={len(test)} output={output}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    coordinate_bytes = (len(train) + len(test)) * 300 * 150 * np.dtype('<f4').itemsize
    required_bytes = coordinate_bytes + 64 * 1024**2  # NPZ metadata and SGN preprocessing logs
    free_bytes = shutil.disk_usage(output.parent).free
    if free_bytes < required_bytes:
        raise OSError(f'Insufficient free space in {output.parent}: need {required_bytes / 1024**3:.2f} GiB, '
                      f'have {free_bytes / 1024**3:.2f} GiB')
    with tempfile.TemporaryDirectory(prefix='.ntu60-build-', dir=output.parent) as temp:
        scratch = Path(temp)
        archive_path = scratch / 'dataset.npz'
        with load_sgn_preprocessing(scratch) as preprocessing, zipfile.ZipFile(archive_path, 'w') as archive:
            write_split(archive, 'train', train, raw_dir, preprocessing)
            if not train_only:
                write_split(archive, 'test', test, raw_dir, preprocessing)
        os.link(archive_path, output)
    print(f'PREPARE_OK {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-only', action='store_true')
    args = parser.parse_args()
    prepare(args.raw_dir.resolve(), args.output.resolve(), train_only=args.train_only)


if __name__ == '__main__':
    main()
