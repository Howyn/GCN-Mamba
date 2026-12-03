# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
from hashlib import sha256
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import numpy as np
import os.path as osp
from pathlib import Path


NTU60_TRAIN_SUBJECTS = (1, 2, 4, 5, 8, 9, 13, 14, 15, 16,
                        17, 18, 19, 25, 27, 28, 31, 34, 35, 38)
NTU60_VAL_SUBJECTS = (9, 18, 34, 38)
NTU60_STATS = Path(__file__).resolve().parent / 'data' / 'ntu' / 'statistics'


def skeleton_split_sha256(x, y):
    """Fingerprint a coordinate and label split without reading other arrays."""
    digest = sha256(np.asarray(x.shape, dtype='<i8').tobytes())
    for start in range(0, len(x), 64):
        block = np.ascontiguousarray(x[start:start + 64], dtype='<f4')
        digest.update(memoryview(block).cast('B'))
    digest.update(np.asarray(y, dtype='<i8').tobytes())
    return digest.hexdigest()


def load_ntu60_cs_npz(path, audit=False, splits=('train', 'test'), include_names=False, train_id_manifest=None):
    """Read SGN-compatible CTR-GCN coordinates in their original order."""
    subjects = np.loadtxt(NTU60_STATS / 'performer.txt', dtype=int)
    labels = np.loadtxt(NTU60_STATS / 'label.txt', dtype=int) - 1
    missing_ids = (NTU60_STATS / 'samples_with_missing_skeletons.txt').read_text().split()
    missing_subjects = np.array([int(name[9:12]) for name in missing_ids], dtype=int)
    missing_labels = np.array([int(name[-3:]) - 1 for name in missing_ids], dtype=int)
    train_subjects = NTU60_TRAIN_SUBJECTS
    test_subjects = sorted(set(subjects) - set(train_subjects))

    split_labels = {}
    with np.load(path, allow_pickle=False) as archive:
        for split, split_subjects in (('train', train_subjects), ('test', test_subjects)):
            if split not in splits:
                continue
            required = (f'x_{split}', f'y_{split}')
            missing = [key for key in required if key not in archive.files]
            if missing:
                raise ValueError(f'{split}: missing NPZ keys {missing}; available keys: {archive.files}')
            in_file_order = labels[np.isin(subjects, split_subjects)]
            by_subject = np.concatenate([labels[subjects == subject] for subject in split_subjects])
            absent = missing_labels[np.isin(missing_subjects, split_subjects)]
            one_hot = archive[f'y_{split}']
            if len(absent) and one_hot.shape == (len(in_file_order) + len(absent), 60):
                full = np.concatenate((in_file_order, absent))
                y, _ = validate_xsub_labels(one_hot, split, full, full)
                order = None
            else:
                y, order = validate_xsub_labels(one_hot, split, in_file_order, by_subject)
            split_labels[split] = (y, order, in_file_order, by_subject)

        arrays = []
        for split, (y, order, in_file_order, by_subject) in split_labels.items():
            x = archive[f'x_{split}']
            if x.shape != (len(y), 300, 150) or x.dtype != np.float32:
                raise ValueError(f'{split}: expected float32 [{len(y)}, 300, 150], got {x.shape} {x.dtype}')
            names_key = f'names_{split}'
            names = archive[names_key] if names_key in archive.files else None
            if names is not None and (names.shape != y.shape or names.dtype.kind != 'U'):
                raise ValueError(f'{split}: {names_key} must have one Unicode sample ID per label')
            removed = 0
            if order is None:
                # Full-size exports can use all-zero rows for the official missing clips.
                keep = np.empty(len(x), dtype=bool)
                for start in range(0, len(x), 256):
                    keep[start:start + 256] = np.any(x[start:start + 256] != 0, axis=(1, 2))
                removed = len(x) - int(keep.sum())
                expected_removed = len(x) - len(in_file_order)
                removed_counts = np.bincount(y[~keep], minlength=60)
                expected_counts = (np.bincount(y, minlength=60)
                                   - np.bincount(in_file_order, minlength=60))
                if removed != expected_removed or not np.array_equal(removed_counts, expected_counts):
                    raise ValueError(f'{split}: full-size X-Sub export has {removed} zero skeletons; '
                                     f'expected exactly {expected_removed} with the official missing-class '
                                     'counts. Use a filtered NPZ or rebuild from raw sample IDs.')
                x, y = x[keep], y[keep]
                if names is not None:
                    names = names[keep]
                order = xsub_label_order(y, in_file_order, by_subject)
            if split == 'train' and train_id_manifest is not None:
                with np.load(train_id_manifest, allow_pickle=False) as id_manifest:
                    verified_names = id_manifest['sample_ids']
                    verified_hash = str(id_manifest['train_sha256'].item())
                if verified_hash != skeleton_split_sha256(x, y):
                    raise ValueError('The verified training ID index belongs to a different coordinate or label export')
                if names is not None and not np.array_equal(names, verified_names):
                    raise ValueError('Verified training IDs disagree with the IDs stored in the source NPZ')
                names = verified_names
            if names is not None and (names.shape != y.shape or names.dtype.kind != 'U'):
                raise ValueError(f'{split}: expected one Unicode sample ID per filtered label')
            ids = 'unavailable'
            if names is not None:
                available = (NTU60_STATS / 'skes_available_name.txt').read_text().split()
                expected_names = [name for name in available
                                  if (int(name[9:12]) in train_subjects) == (split == 'train')]
                if sorted(names) != sorted(expected_names):
                    raise ValueError(f'{split}: {names_key} do not match the filtered official X-Sub sample IDs')
                if not np.array_equal(y, [int(n[-3:]) - 1 for n in names]):
                    raise ValueError(f'{split}: {names_key} and labels disagree row by row')
                ids = 'verified'
            if audit:
                print(f'NPZ {split}: labels={len(y)} class_counts_match_xsub=true '
                      f'label_order={order} removed_empty={removed} sample_ids={ids}', flush=True)
                audit_coordinates(x, split)
            arrays.extend((x, y))
            if include_names:
                if names is None:
                    raise ValueError(f'{split}: canonical sample IDs are required. Rebuild from named raw skeletons.')
                arrays.append(names)
    return tuple(arrays)


def validate_xsub_labels(one_hot, split, in_file_order, by_subject):
    expected_shape = (len(in_file_order), 60)
    if one_hot.shape != expected_shape:
        raise ValueError(f'{split}: y_{split} shape {one_hot.shape}, expected {expected_shape}')
    if one_hot.dtype.kind not in 'buif' or not np.all((one_hot == 0) | (one_hot == 1)):
        raise ValueError(f'{split}: y_{split} must contain binary one-hot values, got dtype {one_hot.dtype}')
    if not np.all(np.count_nonzero(one_hot, axis=1) == 1):
        raise ValueError(f'{split}: y_{split} must contain exactly one class per row')

    labels = one_hot.argmax(axis=1)
    actual = np.bincount(labels, minlength=60)
    expected = np.bincount(in_file_order, minlength=60)
    mismatches = np.flatnonzero(actual != expected)
    if mismatches.size:
        details = ', '.join(f'A{i + 1:03d}={actual[i]}/{expected[i]}' for i in mismatches[:8])
        raise ValueError(f'{split}: X-Sub counts differ in {mismatches.size} classes (actual/expected: {details})')

    return labels, xsub_label_order(labels, in_file_order, by_subject)


def xsub_label_order(labels, in_file_order, by_subject):
    # Other valid producers may reorder samples. Always pair coordinates with the NPZ's labels.
    if np.array_equal(labels, by_subject):
        return 'subject_grouped'
    if np.array_equal(labels, in_file_order):
        return 'source_file'
    return 'other'


def audit_coordinates(x, split):
    two_person = 0
    interior_gaps = 0
    for start in range(0, len(x), 256):
        block = x[start:start + 256]
        if not np.isfinite(block).all():
            raise ValueError(f'{split}: non-finite coordinates near index {start}')
        present = np.any(block.reshape(-1, 300, 2, 25, 3) != 0, axis=(3, 4))
        frames = present.any(axis=2)
        if not frames.any(axis=1).all():
            raise ValueError(f'{split}: empty skeleton near index {start}')
        two_person += int(present.any(axis=1).all(axis=1).sum())
        last = 300 - np.argmax(frames[:, ::-1], axis=1)
        interior_gaps += int((~frames & (np.arange(300) < last[:, None])).any(axis=1).sum())
    print(f'NPZ {split}: shape={x.shape} dtype={x.dtype} '
          f'two_person_samples={two_person} samples_with_zero_frames_before_end={interior_gaps}', flush=True)


class NTUDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = np.array(y, dtype='int')

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return [self.x[index], int(self.y[index])]

class NTUDataLoaders(object):
    def __init__(self, dataset ='NTU', case = 0, aug = 1, seg = 30, data_path=None, subject_validation=False,
                 train_id_manifest=None, raw_train_dir=None):
        self.dataset = dataset
        self.case = case
        self.aug = aug
        self.seg = seg
        self.create_datasets(data_path, subject_validation, train_id_manifest, raw_train_dir)
        if not subject_validation:
            self.train_set = NTUDataset(self.train_X, self.train_Y)
            self.val_set = NTUDataset(self.val_X, self.val_Y)
            self.test_set = NTUDataset(self.test_X, self.test_Y)

    def get_train_loader(self, batch_size, num_workers):
        if self.aug == 0:
            return DataLoader(self.train_set, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              collate_fn=self.collate_fn_fix_val, pin_memory=False, drop_last=True)
        elif self.aug ==1:
            return DataLoader(self.train_set, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              collate_fn=self.collate_fn_fix_train, pin_memory=True, drop_last=True)

    def get_val_loader(self, batch_size, num_workers, drop_last=True):
        return DataLoader(self.val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                          collate_fn=self.collate_fn_fix_val, pin_memory=True, drop_last=drop_last)


    def get_test_loader(self, batch_size, num_workers, drop_last=True):
        return DataLoader(self.test_set, batch_size=batch_size,
                          shuffle=False, num_workers=num_workers,
                          collate_fn=self.collate_fn_fix_test, pin_memory=True, drop_last=drop_last)

    def get_train_size(self):
        return len(self.train_Y)

    def get_val_size(self):
        return len(self.val_Y)

    def get_test_size(self):
        return len(self.test_Y)

    def create_datasets(self, data_path=None, subject_validation=False, train_id_manifest=None, raw_train_dir=None):
        if subject_validation:
            if (self.dataset, self.case) != ('NTU', 0):
                raise ValueError('Subject validation requires NTU60 X-Sub (--case 0)')
            self.metric = 'CS'
            if raw_train_dir is not None:
                from prepare_ntu60_cs import load_raw_training_split

                x, y, names = load_raw_training_split(raw_train_dir)
            else:
                if not data_path or not str(data_path).lower().endswith('.npz'):
                    raise ValueError('Subject validation requires a named or audited NPZ, or raw skeletons')
                x, y, names = load_ntu60_cs_npz(data_path, splits=('train',), include_names=True,
                                               train_id_manifest=train_id_manifest)
            val = np.isin([int(name[9:12]) for name in names], NTU60_VAL_SUBJECTS)
            if len(set(y[val])) != 60 or len(set(y[~val])) != 60:
                raise ValueError('The subject validation split must cover all 60 classes on each side')
            dataset = NTUDataset(x, y)
            self.train_set = Subset(dataset, np.flatnonzero(~val).tolist())
            self.val_set = Subset(dataset, np.flatnonzero(val).tolist())
            self.train_Y, self.train_names = y[~val], names[~val]
            self.val_Y, self.val_names = y[val], names[val]
            return
        if data_path is not None and str(data_path).lower().endswith('.npz'):
            if (self.dataset, self.case) != ('NTU', 0):
                raise ValueError('The CTR-GCN NPZ adapter requires NTU60 X-Sub (--case 0)')
            self.metric = 'CS'
            self.train_X, self.train_Y, self.test_X, self.test_Y = load_ntu60_cs_npz(data_path)
            self.val_X, self.val_Y = self.test_X, self.test_Y
            return

        import h5py

        if self.dataset == 'NTU':
            if self.case ==0:
                self.metric = 'CS'
            elif self.case == 1:
                self.metric = 'CV'
            path = osp.join('./data/ntu', 'NTU_' + self.metric + '.h5')
	#### added: amine
        if self.dataset == 'NTU120':
            if self.case ==0:
                self.metric = 'CSub' 	#'CS'
            elif self.case == 1:
                self.metric = 'CSet' 	#'CV'
            path = osp.join('./data/ntu120', 'NTU_' + self.metric + '.h5')


        with h5py.File(data_path or path, 'r') as f:
            self.train_X = f['x'][:]
            self.train_Y = np.argmax(f['y'][:], -1)
            self.val_X = f['valid_x'][:]
            self.val_Y = np.argmax(f['valid_y'][:], -1)
            self.test_X = f['test_x'][:]
            self.test_Y = np.argmax(f['test_y'][:], -1)

        ## Combine the training data and validation data togehter as ST-GCN
        self.train_X = np.concatenate([self.train_X, self.val_X], axis=0)
        self.train_Y = np.concatenate([self.train_Y, self.val_Y], axis=0)
        self.val_X = self.test_X
        self.val_Y = self.test_Y

    def collate_fn_fix_train(self, batch):
        """Puts each data field into a tensor with outer dimension batch size
        """
        x, y = zip(*batch)

        if self.dataset == 'kinetics' and self.machine == 'philly':
            x = np.array(x)
            x = x.reshape(x.shape[0], x.shape[1],-1)
            x = x.reshape(-1, x.shape[1] * x.shape[2], x.shape[3]*x.shape[4])
            x = list(x)

        x, y = self.Tolist_fix(x, y, train=1)
        lens = np.array([x_.shape[0] for x_ in x], dtype=int)
        idx = lens.argsort()[::-1]  # sort sequence by valid length in descending order
        y = np.array(y)[idx]
        x = torch.stack([torch.from_numpy(x[i]) for i in idx], 0)

        if self.dataset == 'NTU':
            if self.case == 0:
                theta = 0.3
            elif self.case == 1:
                theta = 0.5
        elif self.dataset == 'NTU120':
            theta = 0.3

        #### data augmentation
        x = _transform(x, theta)
        #### data augmentation
        y = torch.LongTensor(y)

        return [x, y]

    def collate_fn_fix_val(self, batch):
        """Puts each data field into a tensor with outer dimension batch size
        """
        x, y = zip(*batch)
        x, y = self.Tolist_fix(x, y, train=1)
        idx = range(len(x))
        y = np.array(y)

        x = torch.stack([torch.from_numpy(x[i]) for i in idx], 0)
        y = torch.LongTensor(y)

        return [x, y]

    def collate_fn_fix_test(self, batch):
        """Puts each data field into a tensor with outer dimension batch size
        """
        x, y = zip(*batch)
        x, labels = self.Tolist_fix(x, y ,train=2)
        idx = range(len(x))
        y = np.array(y)


        x = torch.stack([torch.from_numpy(x[i]) for i in idx], 0)
        y = torch.LongTensor(y)

        return [x, y]

    def Tolist_fix(self, joints, y, train = 1):
        seqs = []

        for idx, seq in enumerate(joints):
            zero_row = []
            for i in range(len(seq)):
                if (seq[i, :] == np.zeros((1, 150))).all():
                        zero_row.append(i)

            seq = np.delete(seq, zero_row, axis = 0)

            seq = turn_two_to_one(seq)
            seqs = self.sub_seq(seqs, seq, train=train)

        return seqs, y

    def sub_seq(self, seqs, seq , train = 1):
        group = self.seg

        if self.dataset == 'SYSU' or self.dataset == 'SYSU_same':
            seq = seq[::2, :]

        if seq.shape[0] < self.seg:
            pad = np.zeros((self.seg - seq.shape[0], seq.shape[1])).astype(np.float32)
            seq = np.concatenate([seq, pad], axis=0)

        ave_duration = seq.shape[0] // group

        if train == 1:
            offsets = np.multiply(list(range(group)), ave_duration) + np.random.randint(ave_duration, size=group)
            seq = seq[offsets]
            seqs.append(seq)

        elif train == 2:
            offsets1 = np.multiply(list(range(group)), ave_duration) + np.random.randint(ave_duration, size=group)
            offsets2 = np.multiply(list(range(group)), ave_duration) + np.random.randint(ave_duration, size=group)
            offsets3 = np.multiply(list(range(group)), ave_duration) + np.random.randint(ave_duration, size=group)
            offsets4 = np.multiply(list(range(group)), ave_duration) + np.random.randint(ave_duration, size=group)
            offsets5 = np.multiply(list(range(group)), ave_duration) + np.random.randint(ave_duration, size=group)

            seqs.append(seq[offsets1])
            seqs.append(seq[offsets2])
            seqs.append(seq[offsets3])
            seqs.append(seq[offsets4])
            seqs.append(seq[offsets5])

        return seqs

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def turn_two_to_one(seq):
    new_seq = list()
    for idx, ske in enumerate(seq):
        if (ske[0:75] == np.zeros((1, 75))).all():
            new_seq.append(ske[75:])
        elif (ske[75:] == np.zeros((1, 75))).all():
            new_seq.append(ske[0:75])
        else:
            new_seq.append(ske[0:75])
            new_seq.append(ske[75:])
    return np.array(new_seq)

def _rot(rot):
    cos_r, sin_r = rot.cos(), rot.sin()
    zeros = rot.new(rot.size()[:2] + (1,)).zero_()
    ones = rot.new(rot.size()[:2] + (1,)).fill_(1)

    r1 = torch.stack((ones, zeros, zeros),dim=-1)
    rx2 = torch.stack((zeros, cos_r[:,:,0:1], sin_r[:,:,0:1]), dim = -1)
    rx3 = torch.stack((zeros, -sin_r[:,:,0:1], cos_r[:,:,0:1]), dim = -1)
    rx = torch.cat((r1, rx2, rx3), dim = 2)

    ry1 = torch.stack((cos_r[:,:,1:2], zeros, -sin_r[:,:,1:2]), dim =-1)
    r2 = torch.stack((zeros, ones, zeros),dim=-1)
    ry3 = torch.stack((sin_r[:,:,1:2], zeros, cos_r[:,:,1:2]), dim =-1)
    ry = torch.cat((ry1, r2, ry3), dim = 2)

    rz1 = torch.stack((cos_r[:,:,2:3], sin_r[:,:,2:3], zeros), dim =-1)
    r3 = torch.stack((zeros, zeros, ones),dim=-1)
    rz2 = torch.stack((-sin_r[:,:,2:3], cos_r[:,:,2:3],zeros), dim =-1)
    rz = torch.cat((rz1, rz2, r3), dim = 2)

    rot = rz.matmul(ry).matmul(rx)
    return rot

def _transform(x, theta):
    x = x.contiguous().view(x.size()[:2] + (-1, 3))
    rot = x.new(x.size()[0],3).uniform_(-theta, theta)
    rot = rot.repeat(1, x.size()[1])
    rot = rot.contiguous().view((-1, x.size()[1], 3))
    rot = _rot(rot)
    x = torch.transpose(x, 2, 3)
    x = torch.matmul(rot, x)
    x = torch.transpose(x, 2, 3)

    x = x.contiguous().view(x.size()[:2] + (-1,))
    return x
