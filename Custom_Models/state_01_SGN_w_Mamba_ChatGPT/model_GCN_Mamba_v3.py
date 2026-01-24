import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from mamba_ssm import Mamba

class GCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCNLayer, self).__init__()
        self.gcn = GCNConv(in_channels, out_channels)

    def forward(self, x):
        batch_size, C, V, T = x.shape
        x = x.permute(0, 3, 2, 1).reshape(batch_size * T, V, C)
        x = x.view(-1, C)
        edge_index = torch.arange(V, device=x.device).repeat(2, 1)
        out = self.gcn(x, edge_index)
        out = out.view(batch_size, T, V, -1).permute(0, 3, 2, 1)
        return out

class MambaLayer(nn.Module):
    def __init__(self, dim):
        super(MambaLayer, self).__init__()
        self.mamba = Mamba(d_model=dim)

    def forward(self, x):
        batch_size, C, V, T = x.shape
        x = x.permute(0, 2, 3, 1).reshape(batch_size * V, T, C)
        out = self.mamba(x)
        out = out.reshape(batch_size, V, T, C).permute(0, 3, 1, 2)
        return out

class HARModel(nn.Module):
    def __init__(self, num_classes=60, input_channels=3, hidden_channels=256, num_layers=3):
        super(HARModel, self).__init__()
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            self.layers.append(GCNLayer(input_channels if i == 0 else hidden_channels, hidden_channels))
            self.layers.append(MambaLayer(hidden_channels))
        
        self.fc = nn.Linear(hidden_channels, num_classes)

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

# Example usage
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size, C, V, T = 8, 3, 25, 20
	
    model = HARModel(num_classes=60).to(device)
    x = torch.randn(batch_size, C, V, T).to(device)
    output = model(x)
    print(output.shape)

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")
    print(model)