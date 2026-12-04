# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
from torch import nn
import torch
import math
########### add mamba
from mamba_ssm import Mamba


class GCN_Mamba(nn.Module):
    def __init__(self, num_classes, dataset, seg, args, bias = True):
        super(GCN_Mamba, self).__init__()

        self.dim1 = 256
        self.dataset = dataset
        self.seg = seg
        num_joint = 25
        # These constants were never part of upstream checkpoints.
        self.register_buffer('spa', self.one_hot(1, num_joint, seg), persistent=False)
        self.register_buffer('tem', self.one_hot(1, seg, num_joint), persistent=False)

        self.tem_embed = embed(self.seg, 64*4, norm=False, bias=bias)
        self.spa_embed = embed(num_joint, 64, norm=False, bias=bias)
        self.joint_embed = embed(3, 64, norm=True, bias=bias)
        self.dif_embed = embed(3, 64, norm=True, bias=bias)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.cnn = local(self.dim1, self.dim1 * 2, bias=bias)
        self.compute_g1 = compute_g_spa(self.dim1 // 2, self.dim1, bias=bias)
        self.gcn1 = gcn_spa(self.dim1 // 2, self.dim1 // 2, bias=bias)
        self.gcn2 = gcn_spa(self.dim1 // 2, self.dim1, bias=bias)
        self.gcn3 = gcn_spa(self.dim1, self.dim1, bias=bias)
        self.fc = nn.Linear(self.dim1 * 2, num_classes)
		##### added:
        self.mamba = Mamba(d_model=self.dim1)
        self.geometry_write = None
        if getattr(args, 'geometry_write', False):
            from geometry_write import GeometryWrite

            self.geometry_write = GeometryWrite()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))

        nn.init.constant_(self.gcn1.w.cnn.weight, 0)
        nn.init.constant_(self.gcn2.w.cnn.weight, 0)
        nn.init.constant_(self.gcn3.w.cnn.weight, 0)


    def encode_tokens(self, input, velocity=None):
        
        # Dynamic Representation
        bs, step, dim = input.size()
        num_joints = dim //3
        input = input.view((bs, step, num_joints, 3))
        input = input.permute(0, 3, 2, 1).contiguous()
        if velocity is None:
            dif = input[:, :, :, 1:] - input[:, :, :, 0:-1]
            dif = torch.cat([dif.new(bs, dif.size(1), num_joints, 1).zero_(), dif], dim=-1)
        else:
            dif = velocity.reshape(bs, step, num_joints, 3).permute(0, 3, 2, 1).contiguous()
        pos = self.joint_embed(input)
        tem1 = self.tem_embed(self.tem.repeat(bs, 1, 1, 1).permute(0, 3, 1, 2))
        spa1 = self.spa_embed(self.spa.repeat(bs, 1, 1, 1).permute(0, 3, 2, 1))
        dif = self.dif_embed(dif)
        dy = pos + dif
        # Joint-level Module
        input= torch.cat([dy, spa1], 1)
        g = self.compute_g1(input)
        input = self.gcn1(input, g)
        input = self.gcn2(input, g)
        input = self.gcn3(input, g)					#[bs:64, c:256, v:25, t:20]
		# Add mamba for Temporal Modeling:
        input = input.permute(0, 2, 3, 1).view(bs, num_joints*step, self.dim1)		
        return input, tem1

    def classify_tokens(self, input, tem1):
        bs, _, num_joints, step = tem1.shape
        input = input.view(bs, num_joints, step, self.dim1).permute(0, 3, 1, 2)
        # print('*** ', input.size()); assert False, 'aaaaaaaaaaaaaaaa'
        
		
		# Frame-level Module
        input = input + tem1
        input = self.cnn(input)
        # Classification
        output = self.maxpool(input)
        output = torch.flatten(output, 1)
        output = self.fc(output)

        return output

    def forward(self, input, reference_mask=None):
        tokens, temporal = self.encode_tokens(input)
        scanned = (self.mamba(tokens) if self.geometry_write is None
                   else self.geometry_write(self.mamba, tokens, input, reference_mask))
        return self.classify_tokens(scanned, temporal)

    def one_hot(self, bs, spa, tem):

        y = torch.arange(spa).unsqueeze(-1)
        y_onehot = torch.FloatTensor(spa, spa)

        y_onehot.zero_()
        y_onehot.scatter_(1, y, 1)

        y_onehot = y_onehot.unsqueeze(0).unsqueeze(0)
        y_onehot = y_onehot.repeat(bs, tem, 1, 1)

        return y_onehot

class norm_data(nn.Module):
    def __init__(self, dim= 64):
        super(norm_data, self).__init__()

        self.bn = nn.BatchNorm1d(dim* 25)

    def forward(self, x):
        bs, c, num_joints, step = x.size()
        x = x.view(bs, -1, step)
        x = self.bn(x)
        x = x.view(bs, -1, num_joints, step).contiguous()
        return x

class embed(nn.Module):
    def __init__(self, dim = 3, dim1 = 128, norm = True, bias = False):
        super(embed, self).__init__()

        if norm:
            self.cnn = nn.Sequential(
                norm_data(dim),
                cnn1x1(dim, 64, bias=bias),
                nn.ReLU(),
                cnn1x1(64, dim1, bias=bias),
                nn.ReLU(),
            )
        else:
            self.cnn = nn.Sequential(
                cnn1x1(dim, 64, bias=bias),
                nn.ReLU(),
                cnn1x1(64, dim1, bias=bias),
                nn.ReLU(),
            )

    def forward(self, x):
        x = self.cnn(x)
        return x

class cnn1x1(nn.Module):
    def __init__(self, dim1 = 3, dim2 =3, bias = True):
        super(cnn1x1, self).__init__()
        self.cnn = nn.Conv2d(dim1, dim2, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.cnn(x)
        return x

class local(nn.Module):
    def __init__(self, dim1 = 3, dim2 = 3, bias = False):
        super(local, self).__init__()
        self.maxpool = nn.AdaptiveMaxPool2d((1, 20))
        self.cnn1 = nn.Conv2d(dim1, dim1, kernel_size=(1, 3), padding=(0, 1), bias=bias)
        self.bn1 = nn.BatchNorm2d(dim1)
        self.relu = nn.ReLU()
        self.cnn2 = nn.Conv2d(dim1, dim2, kernel_size=1, bias=bias)
        self.bn2 = nn.BatchNorm2d(dim2)
        self.dropout = nn.Dropout2d(0.2)

    def forward(self, x1):
        x1 = self.maxpool(x1)
        x = self.cnn1(x1)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.cnn2(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x

class gcn_spa(nn.Module):
    def __init__(self, in_feature, out_feature, bias = False):
        super(gcn_spa, self).__init__()
        self.bn = nn.BatchNorm2d(out_feature)
        self.relu = nn.ReLU()
        self.w = cnn1x1(in_feature, out_feature, bias=False)
        self.w1 = cnn1x1(in_feature, out_feature, bias=bias)


    def forward(self, x1, g):
        x = x1.permute(0, 3, 2, 1).contiguous()
        x = g.matmul(x)
        x = x.permute(0, 3, 2, 1).contiguous()
        x = self.w(x) + self.w1(x1)
        x = self.relu(self.bn(x))
        return x

class compute_g_spa(nn.Module):
    def __init__(self, dim1 = 64 *3, dim2 = 64*3, bias = False):
        super(compute_g_spa, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.g1 = cnn1x1(self.dim1, self.dim2, bias=bias)
        self.g2 = cnn1x1(self.dim1, self.dim2, bias=bias)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x1):

        g1 = self.g1(x1).permute(0, 3, 2, 1).contiguous()
        g2 = self.g2(x1).permute(0, 3, 1, 2).contiguous()
        g3 = g1.matmul(g2)
        g = self.softmax(g3)
        return g
    



if __name__ == '__main__':

    import argparse
    from ptflops import get_model_complexity_info

    bs, c, t, v = 4, 3, 20, 25

    parser = argparse.ArgumentParser(description='Skeleton-Based Action Recgnition')
    #	fit.add_fit_args(parser)
    parser.set_defaults(
        network='GCN_Mamba',
        dataset = 'NTU',
        case = 0,
        batch_size=bs, #64,
        max_epochs=5,
        monitor='val_acc',
        lr=0.001,
        weight_decay=0.0001,
        lr_factor=0.1,
        workers=16, #16,
        print_freq = 20,
        train = 1,
        seg = 20,
        )
    args = parser.parse_args()


    args.num_classes = 60
    model = GCN_Mamba(args.num_classes, args.dataset, args.seg, args)

    x = torch.randn(bs, t, v*c)
    input_size = (bs, t, v*c)

    x = x.cuda()
    model = model.cuda()

    y = model(x)
    print('*** x, y: ', x.size(), y.size())

    # metrics with ptflops package:
    # with torch.cuda.device(0):  # Use GPU if available
    #     flops, params = get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True, verbose=True)
    # print(f"FLOPs: {flops}")
    # print(f"Parameters: {params}")

    # metrics with torchsummary:    # Display summary
    # summary(model, input_size=(3, 224, 224))  # Adjust dimensions to your data

    ####
    from fvcore.nn import FlopCountAnalysis

    flops = FlopCountAnalysis(model, x)
    print(f"FLOPs: {flops.total() / 1e9:.2f} G")
