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
        # Flatten the skeleton data for GCN processing
        batch_size, C, V, T = x.shape
        x = x.permute(0, 3, 2, 1).reshape(batch_size * T, V, C)
        x = x.view(-1, C)  # Flatten for GCN
        edge_index = torch.arange(V, device=x.device).repeat(2, 1)  # Simplified fully connected graph on the correct device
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
    def __init__(self, num_classes=60, input_channels=3, hidden_channels=64, num_layers=3):
        super(HARModel, self).__init__()
        self.gcn_layers = nn.ModuleList([
            GCNLayer(input_channels if i == 0 else hidden_channels, hidden_channels) for i in range(num_layers)
        ])
        self.mamba_layers = nn.ModuleList([
            MambaLayer(hidden_channels) for _ in range(num_layers)
        ])
        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, x):
        for gcn, mamba in zip(self.gcn_layers, self.mamba_layers):
            x = gcn(x)
            x = mamba(x)
            x = F.relu(x)

        x = x.mean(dim=[2, 3])  # Global average pooling over V and T
        out = self.fc(x)
        return out

# Example usage
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size, C, V, T = 8, 3, 25, 20
    model = HARModel(num_classes=60).to(device)
    x = torch.randn(batch_size, C, V, T).to(device)
    output = model(x)
    print(output.shape)  # Expected output: (batch_size, num_classes)
    print(model)
	######### Num Params:
    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")

