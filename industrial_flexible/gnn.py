import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

class OperationGCN(nn.Module):
    """Tiny GCN encoder for job shop operations."""
    def __init__(self, input_dim: int, hidden_dim: int = 16, out_dim: int = 8):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x
