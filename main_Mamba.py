# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import argparse
import time
import shutil
import os
import os.path as osp
import csv
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from data import NTU60_VAL_SUBJECTS, NTUDataLoaders, AverageMeter
import fit
from util import make_dir, get_num_classes

parser = argparse.ArgumentParser(description='Skeleton-Based Action Recgnition')
fit.add_fit_args(parser)
parser.set_defaults(
    network='GCN_Mamba',
    dataset = 'NTU',
    case = 0,
    batch_size=32,
    max_epochs=160,
    monitor='val_acc',
    lr=0.001,
    weight_decay=0.0001,
    lr_factor=0.1,
    workers=16,
    print_freq = 20,
    train = 1,
    seg = 20,
    )
parser.add_argument('--data-path', help='SGN H5 or CTR-GCN NTU60 X-Sub NPZ')
parser.add_argument('--checkpoint', help='Path for the best checkpoint (or weights to test)')
parser.add_argument('--output-dir', help='Directory for training logs and evaluation output')
parser.add_argument('--test-batch-size', type=int, default=32, help='Source clips per five-view test batch')
parser.add_argument('--seed', type=int, default=1337)
parser.add_argument('--subject-validation', action='store_true', help='Train on the named NPZ with held-out subjects; do not load test data')
parser.add_argument('--train-id-manifest', help='Verified training row IDs for an existing CTR-GCN NPZ')
parser.add_argument('--raw-train-dir', help='Decode the official NTU60 training skeletons in memory')
parser.add_argument('--geometry-write', action='store_true', help='Train with geometry-conditioned Mamba writes')


def main(args):
    if args.subject_validation and not args.train:
        raise ValueError('--subject-validation is for training. Use the separate formal evaluation entry afterwards.')
    if args.train_id_manifest and not args.subject_validation:
        raise ValueError('--train-id-manifest requires --subject-validation')
    if args.raw_train_dir and (not args.subject_validation or args.data_path or args.train_id_manifest):
        raise ValueError('--raw-train-dir requires --subject-validation and is exclusive with NPZ inputs')
    if not torch.cuda.is_available():
        raise SystemExit('GCN-Mamba requires CUDA with a working mamba_ssm installation.')
    from model_Mamba import GCN_Mamba

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    save_path = args.output_dir or os.path.join(make_dir(args.dataset), args.network)
    os.makedirs(save_path, exist_ok=True)
    checkpoint = args.checkpoint or osp.join(save_path, '%s_best.pth' % args.case)
    lable_path = osp.join(save_path, '%s_lable.txt' % args.case)
    pred_path = osp.join(save_path, '%s_pred.txt' % args.case)
    if not args.train and not osp.isfile(checkpoint):
        raise SystemExit(f'Checkpoint not found: {checkpoint}')

    args.num_classes = get_num_classes(args.dataset)
    model = GCN_Mamba(args.num_classes, args.dataset, args.seg, args)

    total = get_n_params(model)
    print(model)
    print('The number of parameters: ', total)
    print('The modes is:', args.network)

    model = model.cuda()
    print('******** \n', args, '\n********** \n')
    ntu_loaders = NTUDataLoaders(args.dataset, args.case, seg=args.seg, data_path=args.data_path,
                                 subject_validation=args.subject_validation, train_id_manifest=args.train_id_manifest,
                                 raw_train_dir=args.raw_train_dir)
    if not args.subject_validation:
        test_loader = ntu_loaders.get_test_loader(args.test_batch_size, args.workers, drop_last=False)
    if not args.train:
        test(test_loader, model, checkpoint, lable_path, pred_path)
        return

    criterion = LabelSmoothingLoss(args.num_classes, smoothing=0.1).cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.monitor == 'val_acc':
        mode = 'max'
        monitor_op = np.greater
        best = -float('inf')
        str_op = 'improve'
    elif args.monitor == 'val_loss':
        mode = 'min'
        monitor_op = np.less
        best = float('inf')
        str_op = 'reduce'

    scheduler = MultiStepLR(optimizer, milestones=[80, 110, 130], gamma=0.1)
    # Data loading
    train_loader = ntu_loaders.get_train_loader(args.batch_size, args.workers)
    val_loader = ntu_loaders.get_val_loader(args.batch_size, args.workers, drop_last=False)
    train_size = ntu_loaders.get_train_size()
    val_size = ntu_loaders.get_val_size()


    print('Train on %d samples, validate on %d samples' % (train_size, val_size))
    if args.subject_validation:
        split_path = osp.join(osp.dirname(osp.abspath(checkpoint)), 'subject_split.npz')
        np.savez_compressed(split_path, train_ids=ntu_loaders.train_names, val_ids=ntu_loaders.val_names,
                            val_subjects=NTU60_VAL_SUBJECTS, seed=args.seed)

    best_epoch = 0
    os.makedirs(osp.dirname(osp.abspath(checkpoint)), exist_ok=True)
    earlystop_cnt = 0
    csv_file = osp.join(save_path, '%s_log.csv' % args.case)
    log_res = list()

    # Training
    if args.train ==1:
        for epoch in range(args.start_epoch, args.max_epochs):

            print(epoch, optimizer.param_groups[0]['lr'])

            t_start = time.time()
            train_loss, train_acc = train(train_loader, model, criterion, optimizer, epoch, args.print_freq)
            val_loss, val_acc = validate(val_loader, model, criterion)
            log_res += [[train_loss, train_acc.cpu().numpy(),\
                         val_loss, val_acc.cpu().numpy()]]

            print('Epoch-{:<3d} {:.1f}s\t'
                  'Train: loss {:.4f}\taccu {:.4f}\tValid: loss {:.4f}\taccu {:.4f}'
                  .format(epoch + 1, time.time() - t_start, train_loss, train_acc, val_loss, val_acc))

            current = float(val_loss if mode == 'min' else val_acc)
            if monitor_op(current, best):
                print('Epoch %d: %s %sd from %.4f to %.4f, '
                      'saving model to %s'
                      % (epoch + 1, args.monitor, str_op, best, current, checkpoint))
                best = current
                best_epoch = epoch + 1
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'best': best,
                    'monitor': args.monitor,
                    'optimizer': optimizer.state_dict(),
                    'training_seed': args.seed,
                    'validation_subjects': NTU60_VAL_SUBJECTS if args.subject_validation else None,
                }, checkpoint)
                earlystop_cnt = 0
            else:
                print('Epoch %d: %s did not %s' % (epoch + 1, args.monitor, str_op))
                earlystop_cnt += 1

            scheduler.step()

        print('Best %s: %.4f from epoch-%d' % (args.monitor, best, best_epoch))
        with open(csv_file, 'w') as fw:
            cw = csv.writer(fw)
            cw.writerow(['loss', 'acc', 'val_loss', 'val_acc'])
            cw.writerows(log_res)
        print('Save train and validation log into into %s' % csv_file)

    ### Test
    if args.subject_validation:
        print(f'SUBJECT_TRAIN_OK seed={args.seed} epochs={args.max_epochs} best_epoch={best_epoch}', flush=True)
    else:
        test(test_loader, model, checkpoint, lable_path, pred_path)


def train_batch(inputs, target, model, criterion, optimizer):
    logits = model(inputs.cuda())
    target = target.cuda()
    loss = criterion(logits, target)
    acc = accuracy(logits.detach(), target)[0]
    loss_value = loss.item()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss_value, acc


def train(train_loader, model, criterion, optimizer, epoch, print_freq):
    losses = AverageMeter()
    acces = AverageMeter()
    model.train()

    for i, (inputs, target) in enumerate(train_loader):

        loss, acc = train_batch(inputs, target, model, criterion, optimizer)
        losses.update(loss, inputs.size(0))
        acces.update(acc, inputs.size(0))

        if (i + 1) % print_freq == 0:
            print('Epoch-{:<3d} {:3d} batches\t'
                  'loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'accu {acc.val:.3f} ({acc.avg:.3f})'.format(
                   epoch + 1, i + 1, loss=losses, acc=acces))

    return losses.avg, acces.avg


def validate(val_loader, model, criterion):
    losses = AverageMeter()
    acces = AverageMeter()
    model.eval()

    for i, (inputs, target) in enumerate(val_loader):
        with torch.no_grad():
            output = model(inputs.cuda())
        target = target.cuda()					#async=True
        with torch.no_grad():
            loss = criterion(output, target)

        # measure accuracy and record loss
        acc = accuracy(output.data, target)
        losses.update(loss.item(), inputs.size(0))
        acces.update(acc[0], inputs.size(0))

    return losses.avg, acces.avg


def load_model_weights(model, checkpoint):
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights.get('state_dict', weights), strict=True)
    return {key: weights.get(key) for key in ('epoch', 'training_seed', 'validation_subjects')}


def test(test_loader, model, checkpoint, lable_path, pred_path):
    acces = AverageMeter()
    # load learnt model that obtained best performance on validation set
    load_model_weights(model, checkpoint)
    model.eval()

    label_output = list()
    pred_output = list()

    t_start = time.time()
    for i, (inputs, target) in enumerate(test_loader):
        with torch.no_grad():
            output = model(inputs.cuda())
            output = output.view((-1, inputs.size(0)//target.size(0), output.size(1)))
            output = output.mean(1)

        label_output.append(target.cpu().numpy())
        pred_output.append(output.cpu().numpy())

        acc = accuracy(output.data, target.cuda())				#async=True
        acces.update(acc[0], target.size(0))


    label_output = np.concatenate(label_output, axis=0)
    np.savetxt(lable_path, label_output, fmt='%d')
    pred_output = np.concatenate(pred_output, axis=0)
    np.savetxt(pred_path, pred_output, fmt='%f')

    print('Test: accuracy {:.3f}, clips: {}, time: {:.2f}s'
          .format(acces.avg, acces.count, time.time() - t_start))


def accuracy(output, target):
    batch_size = target.size(0)
    _, pred = output.topk(1, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    correct = correct.view(-1).float().sum(0, keepdim=True)

    return correct.mul_(100.0 / batch_size)

def save_checkpoint(state, filename='checkpoint.pth.tar', is_best=False):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')

def get_n_params(model):
    pp=0
    for p in list(model.parameters()):
        nn=1
        for s in list(p.size()):
            nn = nn*s
        pp += nn
    return pp

class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes, smoothing=0.0, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=self.dim)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=self.dim))

if __name__ == '__main__':
    main(parser.parse_args())
    
