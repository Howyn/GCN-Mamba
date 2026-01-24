# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
from torch import nn
import torch
import math
import numpy as np

class SGN(nn.Module):
    def __init__(self, num_classes, dataset, seg, args, bias = True):
        super(SGN, self).__init__()

        self.dim1 = 256
        self.dataset = dataset
        self.seg = seg
        num_joint = 25
        bs = args.batch_size
        if args.train:
            self.spa = self.one_hot(bs, num_joint, self.seg)
            self.spa = self.spa.permute(0, 3, 2, 1).cuda()
            self.tem = self.one_hot(bs, self.seg, num_joint)
            self.tem = self.tem.permute(0, 3, 1, 2).cuda()
            ####### Adjacency Matrix A: 
            self.convA1 = nn.Conv2d(1, seg, kernel_size=1)
            self.convA2 = nn.Conv2d(1, bs, kernel_size=1)
        else:
            self.spa = self.one_hot(32, num_joint, self.seg)
            self.spa = self.spa.permute(0, 3, 2, 1).cuda()
            self.tem = self.one_hot(32, self.seg, num_joint)
            self.tem = self.tem.permute(0, 3, 1, 2).cuda()
            ####### Adjacency Matrix A: 
            self.convA1 = nn.Conv2d(1, seg, kernel_size=1)
            self.convA2 = nn.Conv2d(1, 32 , kernel_size=1)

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
        ####### Adjacency Matrix A: 
#        self.convA1 = nn.Conv2d(1, seg, kernel_size=1)
#        self.convA2 = nn.Conv2d(1, bs, kernel_size=1)
        
        self.A = get_adjacency_matrix().cuda()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))

        nn.init.constant_(self.gcn1.w.cnn.weight, 0)
        nn.init.constant_(self.gcn2.w.cnn.weight, 0)
        nn.init.constant_(self.gcn3.w.cnn.weight, 0)


    def forward(self, input):
        
        # Dynamic Representation
        bs, step, dim = input.size()
        num_joints = dim //3
        input = input.view((bs, step, num_joints, 3))
        input = input.permute(0, 3, 2, 1).contiguous()
        dif = input[:, :, :, 1:] - input[:, :, :, 0:-1]
        dif = torch.cat([dif.new(bs, dif.size(1), num_joints, 1).zero_(), dif], dim=-1)
        pos = self.joint_embed(input)
        tem1 = self.tem_embed(self.tem)
        spa1 = self.spa_embed(self.spa)
        dif = self.dif_embed(dif)
        dy = pos + dif
        # Joint-level Module
        input= torch.cat([dy, spa1], 1)
        g = self.compute_g1(input)
        ############ use A insteed of g:
        A = self.convA2(self.convA1(self.A).permute(1, 0, 2, 3)).permute(1, 0, 2, 3)     # [(1, 1, 25, 25) -> (1, seg=20, 25, 25) -> (20, 1, 25, 25)] --> (20, bs, 25, 25) --> (bs, 20, 25, 25)
        print('**** g, A, input:', g.size(), A.size(), input.size()); assert False, 'aaaaaaaaaaaaaaaaaa'
        input = self.gcn1(input, torch.max(g, A)) #(input, g) 
        input = self.gcn2(input, torch.max(g, A))
        input = self.gcn3(input, torch.max(g, A))
        # Frame-level Module
        input = input + tem1.contiguous()
        input = self.cnn(input)
        # Classification
        output = self.maxpool(input)
        output = torch.flatten(output, 1)
        output = self.fc(output)

        return output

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
        
        
###################################################################### Adjacency Matrix

def get_adjacency_matrix():
    # Initialize the adjacency matrix as a 25x25 zero matrix
    A = np.zeros((25, 25), dtype=np.float32)

    # Manually define the adjacency relationships based on NTU RGB+D skeleton structure
    # Let's assume the joints are indexed from 1 to 25 as per the NTU RGB+D dataset

    # Head to neck
    A[0, 1] = A[1, 0] = 1  # Head to Neck

    # Neck to shoulders
    A[1, 2] = A[2, 1] = 1  # Neck to Right Shoulder
    A[1, 5] = A[5, 1] = 1  # Neck to Left Shoulder

    # Right side of the body (Shoulder, Elbow, Wrist)
    A[2, 3] = A[3, 2] = 1  # Right Shoulder to Right Elbow
    A[3, 4] = A[4, 3] = 1  # Right Elbow to Right Wrist
    A[4, 16] = A[16, 4] = 1  # Right Wrist to Chest (Spine)

    # Left side of the body (Shoulder, Elbow, Wrist)
    A[5, 6] = A[6, 5] = 1  # Left Shoulder to Left Elbow
    A[6, 7] = A[7, 6] = 1  # Left Elbow to Left Wrist
    A[7, 16] = A[16, 7] = 1  # Left Wrist to Chest (Spine)

    # Spine and torso
    A[15, 1] = A[1, 15] = 1  # Spine to Neck
    A[15, 16] = A[16, 15] = 1  # Spine to Chest

    # Right side of the lower body (Hip, Knee, Ankle)
    A[8, 9] = A[9, 8] = 1  # Right Hip to Right Knee
    A[9, 10] = A[10, 9] = 1  # Right Knee to Right Ankle
    A[10, 19] = A[19, 10] = 1  # Right Ankle to Right Foot
    A[19, 21] = A[21, 19] = 1  # Right Foot to Right Toe

    # Left side of the lower body (Hip, Knee, Ankle)
    A[11, 12] = A[12, 11] = 1  # Left Hip to Left Knee
    A[12, 13] = A[13, 12] = 1  # Left Knee to Left Ankle
    A[13, 20] = A[20, 13] = 1  # Left Ankle to Left Foot
    A[20, 22] = A[22, 20] = 1  # Left Foot to Left Toe

    # Eyes and nose
    A[0, 23] = A[23, 0] = 1  # Head to Right Eye
    A[0, 24] = A[24, 0] = 1  # Head to Left Eye
#    A[0, 25] = A[25, 0] = 1  # Head to Nose

    # Add self-connections (diagonal)
    for i in range(25):
        A[i, i] = 1  # Each joint is connected to itself
    
    return torch.tensor(A).unsqueeze(0).unsqueeze(0)



    
    

if __name__ == '__main__': 
    import argparse
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    parser = argparse.ArgumentParser(description='Skeleton-Based Action Recgnition')
    
    bs = 4
    
    #	fit.add_fit_args(parser)
    parser.set_defaults(
        network='SGN',
        dataset='NTU',
        case=0,
        batch_size=bs,  # 64,
        max_epochs=5,
        monitor='val_acc',
        lr=0.001,
        weight_decay=0.0001,
        lr_factor=0.1,
        workers=4,  # 16,
        print_freq=20,
        train=1,
        seg=20,
    )
    args = parser.parse_args()

    args.num_classes = 60
    model = SGN(args.num_classes, args.dataset, args.seg, args)

    #	x = torch.randn(2, 3, 10, 15)
    x = torch.randn(bs, 20, 75)
    #	x = x.cuda()
    #	model = model.cuda()
    #
    #	cnn = cnn1x1(3, 3, bias=True).cuda()
    #	y = cnn(x)

    x = x.cuda()
    model = model.cuda()

    y = model(x)
    print('*** x, y: ', x.size(), y.size())
    ##########################################################
    # Usage
    A_ntu_rgbd = get_adjacency_matrix()
    
    ################## Plot the A matrix:
    # Convert the tensor to a numpy array for plotting
    """
    A_np = A_ntu_rgbd[0, 0].numpy()

    # Joint names for NTU RGB+D
    joint_names = [
        "Head", "Neck", "Right Shoulder", "Right Elbow", "Right Wrist",
        "Left Shoulder", "Left Elbow", "Left Wrist", "Right Hip", "Right Knee",
        "Right Ankle", "Left Hip", "Left Knee", "Left Ankle", "Spine",
        "Chest", "Right Hand", "Left Hand", "Right Foot", "Left Foot",
        "Right Toe", "Left Toe", "Right Eye", "Left Eye", "Nose"
    ]

    # Set up the figure and axis
    plt.figure(figsize=(10, 8))
    sns.set(font_scale=1.2)

    # Plot the adjacency matrix
    sns.heatmap(A_np, cmap="Blues", cbar=True, annot=False, fmt="d", xticklabels=joint_names, yticklabels=joint_names)

    # Rotate the tick labels for better readability
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    # Add labels and title
    plt.xlabel('Joints')
    plt.ylabel('Joints')
    plt.title('Adjacency Matrix of NTU RGB+D Skeleton')

    # Show the plot
    plt.tight_layout()
    plt.show()
    """
    ##############################
