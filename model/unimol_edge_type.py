import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianLayerEdgeType(nn.Module):
    """
    Uni-Mol style: distance -> (mul[type]*d + bias[type]) -> Gaussian RBF(K)
    edge_type here is: source*V^2 + i*V + j, source in {0,1}

    This module is the distance/type encoder you provided (kept consistent).
    """
    def __init__(self, K: int = 16, edge_types: int = 1250):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)

        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.mul.weight, 1.0)
        nn.init.constant_(self.bias.weight, 0.0)

    @staticmethod
    def gaussian(x, mean, std):
        return torch.exp(-0.5 * ((x - mean) / std) ** 2)

    def forward(self, dist, edge_type):
        """
        dist: (N, E) float
        edge_type: (N, E) long
        return: (N, E, K)
        """
        mul = self.mul(edge_type).type_as(dist)    # (N,E,1)
        bias = self.bias(edge_type).type_as(dist)  # (N,E,1)

        x = mul * dist.unsqueeze(-1) + bias        # (N,E,1)
        x = x.expand(-1, -1, self.K)               # (N,E,K)

        mean = self.means.weight.float().view(-1)  # (K,)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return self.gaussian(x.float(), mean, std).type_as(dist)


def build_edge_type(V: int, source: int = 0, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    edge_type = source*V^2 + i*V + j
    return (1, V*V) long
    """
    idx = torch.arange(V, device=device)
    ii = idx.view(V, 1).expand(V, V)
    jj = idx.view(1, V).expand(V, V)
    et = source * (V * V) + ii * V + jj
    return et.reshape(1, V * V).long()


def resample_time_tensor(x: torch.Tensor, new_T: int, dim: int = 2) -> torch.Tensor:
    """
    Resample tensor along time dimension to exactly new_T using index mapping.
    Works for pair_state: (N, H, T, V, V) with dim=2, or any tensor with time dim.
    """
    old_T = x.size(dim)
    if old_T == new_T:
        return x
    idx = torch.linspace(0, old_T - 1, steps=new_T, device=x.device).round().long()
    return x.index_select(dim, idx)


class UniMolPairInitializer(nn.Module):
    """
    Build per-frame Uni-Mol style pair bias from raw xyz coordinates:
      coord (N, 3, T, V)
      -> dist per frame (N, T, V, V)
      -> flatten to (N*T, E=V*V)
      -> GaussianLayerEdgeType -> (N*T, E, K)
      -> reshape back and project to head-wise bias: (N, H, T, V, V)
    """
    def __init__(self, V: int, num_heads: int = 8, K: int = 16, source: int = 0):
        super().__init__()
        self.V = V
        self.E = V * V
        self.num_heads = num_heads
        self.K = K
        self.source = source

        # edge_types should be 2*V^2 to support source in {0,1}
        self.gauss = GaussianLayerEdgeType(K=K, edge_types=2 * V * V)
        self.proj = nn.Linear(K, num_heads, bias=False)

        self.register_buffer("edge_type_flat", build_edge_type(V, source=source, device=None), persistent=False)

    def forward(self, coord: torch.Tensor) -> torch.Tensor:
        """
        coord: (N, 3, T, V)
        return: pair_state (N, H, T, V, V)
        """
        N, _, T, V = coord.shape
        assert V == self.V, f"V mismatch: got {V}, expect {self.V}"

        # (N*T, V, 3)
        p = coord.permute(0, 2, 3, 1).contiguous().view(N * T, V, 3)
        dist = torch.cdist(p, p)  # (N*T, V, V)

        dist_flat = dist.view(N * T, self.E)  # (N*T, E)

        edge_type = self.edge_type_flat.to(coord.device).expand(N * T, self.E)  # (N*T, E)

        basis = self.gauss(dist_flat, edge_type)  # (N*T, E, K)
        bias = self.proj(basis)                   # (N*T, E, H)

        bias = bias.view(N, T, V, V, self.num_heads).permute(0, 4, 1, 2, 3).contiguous()
        # (N, H, T, V, V)
        return bias
