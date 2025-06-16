import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

class GraphRecGNN(nn.Module):
    """Simple 2-layer GCN for user-artist graph."""
    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = torch.relu(h)
        h = self.conv2(h, edge_index)
        return h
