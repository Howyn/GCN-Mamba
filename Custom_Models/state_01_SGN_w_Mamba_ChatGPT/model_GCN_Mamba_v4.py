import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, BatchNorm
from mamba_ssm import Mamba

# Adjacency matrix for NTU-RGB+D skeleton graph (ST-GCN format)
NTU_ADJ_MATRIX = torch.ones((25, 25), dtype=torch.float32)  # Replace with actual ST-GCN adjacency matrix

class GCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCNLayer, self).__init__()
        self.gcn1 = GCNConv(in_channels, out_channels)
        self.gcn2 = GCNConv(out_channels, out_channels)
        self.norm = BatchNorm(out_channels)

    def forward(self, x):
        batch_size, C, V, T = x.shape
        x = x.permute(0, 3, 2, 1).reshape(batch_size * T, V, C)
        x = x.view(-1, C)
        edge_index = NTU_ADJ_MATRIX.nonzero().t().contiguous().to(x.device)	#edge_index = NTU_ADJ_MATRIX.nonzero(as_tuple=True)  # Proper ST-GCN adjacency handling
        out = self.gcn1(x, edge_index)
        out = F.relu(out)
        out = self.gcn2(out, edge_index)
        out = self.norm(out)
        out = out.view(batch_size, T, V, -1).permute(0, 3, 2, 1)
        return out

class MambaLayer(nn.Module):
    def __init__(self, dim):
        super(MambaLayer, self).__init__()
        self.mamba = Mamba(d_model=dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        batch_size, C, V, T = x.shape
        x = x.permute(0, 2, 3, 1).reshape(batch_size * V, T, C)
        out = self.mamba(x)
        out = self.norm(out)
        out = out.reshape(batch_size, V, T, C).permute(0, 3, 1, 2)
        return out

class HARModel(nn.Module):
    def __init__(self, num_classes=60, input_channels=3, hidden_channels=256, num_layers=3, dropout=0.3):
        super(HARModel, self).__init__()
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            self.layers.append(GCNLayer(input_channels if i == 0 else hidden_channels, hidden_channels))
            self.layers.append(MambaLayer(hidden_channels))
        
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes)
        )

    def forward(self, x):
	    # Dynamic Representation
        bs, step, dim = x.size()
        num_joints = dim //3
        x = x.view((bs, step, num_joints, 3))    #bs, t, v, c
        x = x.permute(0, 3, 2, 1).contiguous()   #bs, c, v, t
	
        for layer in self.layers:
            x = layer(x)
            x = F.relu(x)
        
        x = x.mean(dim=[2, 3])
        out = self.fc(x)
        return out

# Training setup
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size, C, V, T = 64, 3, 25, 20  # Increased batch size
    model = HARModel(num_classes=60).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    x = torch.randn(batch_size, C, V, T).to(device)
    output = model(x)
    print(output.shape)

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")
