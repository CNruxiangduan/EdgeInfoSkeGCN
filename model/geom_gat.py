import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as pyg_softmax


class RBFLayer(nn.Module):
    def __init__(self, num_kernels=16, d_min=0.0, d_max=2.0, gamma=None):
        super().__init__()
        centers = torch.linspace(d_min, d_max, num_kernels)
        self.register_buffer("centers", centers)
        if gamma is None:
            step = (d_max - d_min) / max(num_kernels - 1, 1)
            gamma = 1.0 / (step * step + 1e-8)
        self.gamma = float(gamma)

    def forward(self, d):
        if d.dim() == 2:
            d = d.unsqueeze(-1)
        return torch.exp(-self.gamma * (d - self.centers.view(1, 1, -1)) ** 2)


class PairBiasEncoder(nn.Module):
    def __init__(self, num_edge_types, type_emb_dim=16, rbf_kernels=16, num_heads=8, hidden=64):
        super().__init__()
        self.type_emb = nn.Embedding(num_edge_types, type_emb_dim)
        self.rbf = RBFLayer(num_kernels=rbf_kernels)
        in_dim = type_emb_dim + rbf_kernels
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_heads),
        )
        self.bias_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, dist, edge_type):
        rbf = self.rbf(dist)  # (BT,E,K)
        te = self.type_emb(edge_type).view(1, -1, self.type_emb.embedding_dim)
        te = te.expand(dist.size(0), -1, -1)  # (BT,E,D)
        feat = torch.cat([rbf, te], dim=-1)
        return self.mlp(feat) * self.bias_scale  # (BT,E,H)


def build_extended_edges(edge_index_48, edge_type_48, num_real, num_virtual):
    """
    48 real-real edges + sparse fixed virtual connections (8 joints per virtual) + virtual self-loops.
    Type ids:
      0..47 real-real
      48 real->virtual
      49 virtual->real
      50 virtual self-loop
    """
    device = edge_index_48.device
    src_list = [edge_index_48[0].long()]
    dst_list = [edge_index_48[1].long()]
    type_list = [edge_type_48.long()]

    base = 48
    TYPE_R2V = base + 0
    TYPE_V2R = base + 1
    TYPE_VSELF = base + 2

    fixed_groups = [
        [0, 1, 2, 3, 20, 4, 8, 12],          # torso-ish
        [4, 5, 6, 7, 12, 13, 14, 15],        # left
        [8, 9, 10, 11, 16, 17, 18, 19],      # right
    ]

    if num_virtual > 0:
        for v in range(num_virtual):
            real_ids = torch.tensor(fixed_groups[v % 3], device=device, dtype=torch.long)
            virt_id = num_real + v
            virt_ids = torch.full_like(real_ids, virt_id)

            src_list.append(real_ids)
            dst_list.append(virt_ids)
            type_list.append(torch.full_like(real_ids, TYPE_R2V))

            src_list.append(virt_ids)
            dst_list.append(real_ids)
            type_list.append(torch.full_like(real_ids, TYPE_V2R))

        virt = torch.arange(num_virtual, device=device, dtype=torch.long) + num_real
        src_list.append(virt)
        dst_list.append(virt)
        type_list.append(torch.full_like(virt, TYPE_VSELF))

    ext_src = torch.cat(src_list, dim=0)
    ext_dst = torch.cat(dst_list, dim=0)
    ext_type = torch.cat(type_list, dim=0)

    ext_edge_index = torch.stack([ext_src, ext_dst], dim=0)
    meta = dict(num_edge_types=base + 3)
    return ext_edge_index, ext_type, meta


class SkeletonEdgeGATWithVirtual(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_heads,
        edge_index_48,
        edge_type_48,
        num_real=25,
        num_virtual=3,
        rbf_kernels=16,
        type_emb_dim=16,
        attn_dropout=0.1,
    ):
        super().__init__()
        assert out_channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        self.out_channels = out_channels

        self.num_real = num_real
        self.num_virtual = num_virtual
        self.num_total = num_real + num_virtual

        ext_edge_index, ext_edge_type, meta = build_extended_edges(
            edge_index_48.long(), edge_type_48.long(), num_real, num_virtual
        )
        self.register_buffer("edge_index", ext_edge_index)
        self.register_buffer("edge_type", ext_edge_type)
        self.num_edge_types = meta["num_edge_types"]

        self.Wq = nn.Linear(in_channels, out_channels, bias=False)
        self.Wk = nn.Linear(in_channels, out_channels, bias=False)
        self.Wv = nn.Linear(in_channels, out_channels, bias=False)

        self.attn_vec = nn.Parameter(torch.empty(num_heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.pair_bias = PairBiasEncoder(
            num_edge_types=self.num_edge_types,
            type_emb_dim=type_emb_dim,
            rbf_kernels=rbf_kernels,
            num_heads=num_heads,
        )
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.out_proj = nn.Linear(out_channels, out_channels, bias=False)

    def forward(self, x_real, joint_real, hyper_joint):
        """
        x_real: (B,C,T,V_real) where B=N*M
        joint_real: (B,3,T,V_real) aligned to x_real
        hyper_joint: (V_virtual,C)
        """
        B, C, T, V = x_real.shape
        assert V == self.num_real, (V, self.num_real)
        assert joint_real.dim() == 4 and joint_real.shape[0] == B and joint_real.shape[2] == T and joint_real.shape[3] == V, \
            (joint_real.shape, x_real.shape)

        device = x_real.device

        if self.num_virtual > 0:
            h = hyper_joint.view(1, 1, self.num_virtual, C).expand(B, T, self.num_virtual, C)
            x_bt = x_real.permute(0, 2, 3, 1).contiguous()  # (B,T,V,C)
            x_bt = torch.cat([x_bt, h], dim=2)              # (B,T,Vtot,C)
        else:
            x_bt = x_real.permute(0, 2, 3, 1).contiguous()

        x_bt = x_bt.view(B * T, self.num_total, C)

        p_real = joint_real.permute(0, 2, 3, 1).contiguous()  # (B,T,V,3)
        if self.num_virtual > 0:
            p_virt = torch.zeros(B, T, self.num_virtual, 3, device=device, dtype=p_real.dtype)
            p_bt = torch.cat([p_real, p_virt], dim=2).view(B * T, self.num_total, 3)
        else:
            p_bt = p_real.view(B * T, self.num_total, 3)

        src, dst = self.edge_index[0], self.edge_index[1]
        E = src.numel()

        q = self.Wq(x_bt).view(B * T, self.num_total, self.num_heads, self.head_dim)
        k = self.Wk(x_bt).view(B * T, self.num_total, self.num_heads, self.head_dim)
        v = self.Wv(x_bt).view(B * T, self.num_total, self.num_heads, self.head_dim)

        q_dst = q[:, dst, :, :]
        k_src = k[:, src, :, :]
        v_src = v[:, src, :, :]

        cat = torch.cat([q_dst, k_src], dim=-1)
        node_logit = (cat * self.attn_vec.view(1, 1, self.num_heads, -1)).sum(dim=-1)
        node_logit = F.leaky_relu(node_logit, negative_slope=0.2)

        p_src = p_bt[:, src, :]
        p_dst = p_bt[:, dst, :]
        dist = torch.norm(p_src - p_dst, dim=-1)

        bias = self.pair_bias(dist, self.edge_type)
        logit = node_logit + bias

        logit_bh = logit.permute(0, 2, 1).contiguous().view((B * T) * self.num_heads, E)
        idx = dst.view(1, E).expand((B * T) * self.num_heads, E).reshape(-1)
        alpha = pyg_softmax(logit_bh.reshape(-1), index=idx)
        alpha = self.attn_dropout(alpha).view((B * T) * self.num_heads, E, 1)

        v_bh = v_src.permute(0, 2, 1, 3).contiguous().view((B * T) * self.num_heads, E, self.head_dim)
        msg = alpha * v_bh

        out = torch.zeros((B * T) * self.num_heads, self.num_total, self.head_dim, device=device, dtype=msg.dtype)
        out = out.index_add(1, dst, msg)

        out = out.view(B * T, self.num_heads, self.num_total, self.head_dim).permute(0, 2, 1, 3).contiguous()
        out = out.view(B * T, self.num_total, self.out_channels)
        out = self.out_proj(out)

        out = out.view(B, T, self.num_total, self.out_channels).permute(0, 3, 1, 2).contiguous()
        return out