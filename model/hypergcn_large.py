import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        if hasattr(m, 'bias') and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)


def ntu_neighbor_edge_index(device=None):
    inward_ori_index = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6),
                        (8, 7), (9, 21), (10, 9), (11, 10), (12, 11), (13, 1),
                        (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18),
                        (20, 19), (22, 8), (23, 8), (24, 12), (25, 12)]
    inward = [(i - 1, j - 1) for (i, j) in inward_ori_index]
    outward = [(j, i) for (i, j) in inward]
    neighbor = inward + outward
    src = [a for (a, b) in neighbor]
    dst = [b for (a, b) in neighbor]
    return torch.tensor([src, dst], dtype=torch.long, device=device)


class GaussianLayerEdgeType(nn.Module):
    def __init__(self, K=16, edge_types=1250):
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
        mul = self.mul(edge_type).type_as(dist)
        bias = self.bias(edge_type).type_as(dist)
        x = mul * dist.unsqueeze(-1) + bias
        x = x.expand(-1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return self.gaussian(x.float(), mean, std).type_as(dist)


class EdgeNodeMPNN(nn.Module):
    def __init__(
        self,
        V,
        in_channels,
        num_subset=8,
        topk=8,
        rbf_k=16,
        node_proj_dim=32,
        edge_dim=64,
        edge_types=None,
    ):
        super().__init__()
        self.V = V
        self.num_subset = num_subset
        self.topk = topk
        if edge_types is None:
            edge_types = 2 * V * V
        self.edge_types = edge_types

        self.rbf = GaussianLayerEdgeType(K=rbf_k, edge_types=edge_types)
        self.node_u = nn.Linear(in_channels, node_proj_dim)

        self.edge_mlp = nn.Sequential(
            nn.Linear(rbf_k + 2 * node_proj_dim, edge_dim),
            nn.ReLU(inplace=True),
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU(inplace=True),
        )
        self.gate_mlp = nn.Linear(edge_dim, num_subset)
        self.beta = nn.Parameter(torch.tensor(1.0))

    def build_geo_topk_edges(self, joint_mean):
        dist_mat = torch.cdist(joint_mean, joint_mean)
        inf = torch.full((self.V,), float('inf'), device=dist_mat.device, dtype=dist_mat.dtype)
        dist_mat = dist_mat + torch.diag(inf).unsqueeze(0)
        _, nn_idx = torch.topk(dist_mat, k=self.topk, dim=-1, largest=False)
        src = torch.arange(self.V, device=dist_mat.device).view(1, self.V, 1).expand(joint_mean.size(0), -1, self.topk)
        dst = nn_idx
        return src.reshape(joint_mean.size(0), -1), dst.reshape(joint_mean.size(0), -1)

    def forward(self, x, joint, skel_edge_index):
        N, C, T, V = x.shape
        assert V == self.V

        joint_mean = joint.permute(0, 2, 3, 1).contiguous().mean(dim=1)
        x_mean = x.mean(dim=2).permute(0, 2, 1).contiguous()
        u = self.node_u(x_mean)

        src_s = skel_edge_index[0].long().to(x.device)
        dst_s = skel_edge_index[1].long().to(x.device)
        E_skel = src_s.numel()
        src_s = src_s.view(1, -1).expand(N, -1)
        dst_s = dst_s.view(1, -1).expand(N, -1)

        src_g, dst_g = self.build_geo_topk_edges(joint_mean)
        E_geo = src_g.size(1)

        src = torch.cat([src_s, src_g], dim=1)
        dst = torch.cat([dst_s, dst_g], dim=1)
        E = src.size(1)

        source = torch.cat([
            torch.zeros((N, E_skel), device=x.device, dtype=torch.long),
            torch.ones((N, E_geo), device=x.device, dtype=torch.long),
        ], dim=1)

        pair = src * V + dst
        edge_type = source * (V * V) + pair
        edge_type = edge_type.clamp(0, self.edge_types - 1)

        p_src = joint_mean.gather(1, src.unsqueeze(-1).expand(-1, -1, 3))
        p_dst = joint_mean.gather(1, dst.unsqueeze(-1).expand(-1, -1, 3))
        dist = torch.norm(p_src - p_dst, dim=-1)

        rbf = self.rbf(dist, edge_type)

        u_i = u.gather(1, src.unsqueeze(-1).expand(-1, -1, u.size(-1)))
        u_j = u.gather(1, dst.unsqueeze(-1).expand(-1, -1, u.size(-1)))

        e_in = torch.cat([rbf, u_i, u_j], dim=-1)
        e = self.edge_mlp(e_in)

        gate = torch.sigmoid(self.gate_mlp(e))
        gate = gate.permute(0, 2, 1).contiguous()

        g_mat = torch.zeros((N, self.num_subset, V, V), device=x.device, dtype=x.dtype)
        n_idx = torch.arange(N, device=x.device).view(N, 1).expand(N, E)
        for k in range(self.num_subset):
            g_mat[n_idx, k, src, dst] = gate[:, k, :].type_as(x)

        g_sum = g_mat.sum(dim=-1, keepdim=True) + 1e-8
        g_mat = g_mat / g_sum
        return g_mat, self.beta


class HYPERGC(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        vertex_nums,
        virtual_num,
        A,
        hyper=True,
        num_subset=8,
        rel_reduction=4,
        mp_topk=8,
        mp_rbf_k=16,
        mp_node_proj_dim=32,
        mp_edge_dim=64,
    ):
        super(HYPERGC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.vertex_nums = vertex_nums
        self.virtual_num = virtual_num
        self.rel_reduction = rel_reduction
        self.num_subset = num_subset
        self.hyper = hyper

        mid_in_channels = in_channels // num_subset
        mid_out_channels = out_channels // num_subset
        self.mid_in_channels = mid_in_channels
        self.mid_out_channels = mid_out_channels

        if self.hyper:
            self.hidden_channels = max(1, mid_in_channels // rel_reduction)
            self.to_V = nn.Conv1d(in_channels, num_subset * self.hidden_channels, kernel_size=1, groups=num_subset)
            self.to_W = nn.Sequential(
                nn.Conv1d(in_channels, num_subset * self.hidden_channels, kernel_size=1, groups=num_subset),
                nn.LeakyReLU(),
                nn.Conv1d(num_subset * self.hidden_channels, num_subset, kernel_size=1),
                nn.Tanh()
            )
            self.softmax = nn.Softmax(dim=-1)
            self.alpha_feat = nn.Parameter(torch.ones(1))
        else:
            self.alpha_feat = nn.Parameter(torch.zeros(1))

        self.hyper_joint = nn.Parameter(torch.randn(self.virtual_num, in_channels))

        self.skel_edge_index = ntu_neighbor_edge_index(device=None)
        self.mpnn = EdgeNodeMPNN(
            V=vertex_nums,
            in_channels=in_channels,
            num_subset=num_subset,
            topk=mp_topk,
            rbf_k=mp_rbf_k,
            node_proj_dim=mp_node_proj_dim,
            edge_dim=mp_edge_dim,
            edge_types=2 * vertex_nums * vertex_nums
        )

        self.conv_d = nn.Conv2d(in_channels, out_channels, kernel_size=1, groups=num_subset)
        self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.edge_importance = nn.Parameter(torch.ones(A.shape))

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)
        if self.hyper:
            conv_init(self.to_V)
            conv_init(self.to_W[0])
            conv_init(self.to_W[2])
        conv_init(self.conv_d)

    def hyper_norm(self, H, W):
        w = torch.diag_embed(W)
        norm_w = torch.norm(H, 1, dim=2, keepdim=True) + 1e-8
        w_ = w / norm_w

        H_w = H @ w
        norm_v = torch.norm(H_w, 1, dim=3, keepdim=True) + 1e-8
        h_ = H_w / norm_v
        A = h_ @ w_ @ H.transpose(3, 2)
        return A

    def a_norm(self, A):
        d_r = torch.norm(A, 1, dim=2, keepdim=True) + 1e-8
        return A / d_r

    def forward(self, x, joint=None):
        if joint is None:
            joint = x[:, :3].contiguous()

        N, C, T, V = x.size()
        assert V == self.vertex_nums

        h_x = self.hyper_joint
        h_x = (h_x.T).unsqueeze(1)
        x_aug = torch.cat([x, h_x.unsqueeze(0).repeat(N, 1, T, 1)], dim=-1)
        V_aug = V + self.virtual_num

        A = self.PA.to(x.device)
        A = self.edge_importance * A
        A = self.a_norm(A)
        A = A.unsqueeze(0).repeat(N, 1, 1, 1)

        if self.hyper:
            t_x = x_aug.mean(2)
            v_x = self.to_V(t_x)
            dis_v_x = v_x.view(N, self.num_subset, self.hidden_channels, V_aug)
            dis_v_x = dis_v_x.permute(0, 1, 3, 2).contiguous()
            distance_x = torch.cdist(dis_v_x, dis_v_x)
            H = torch.zeros_like(distance_x)

            topk_v, topk_indices = torch.topk(distance_x, 9, largest=False)
            topk_v = self.softmax(-topk_v)
            H = torch.scatter(H, 3, topk_indices, topk_v)

            W = self.to_W(t_x)
            G_feat = self.hyper_norm(H, W)

            alpha_feat = self.relu(self.alpha_feat)
            A = A + alpha_feat * G_feat

        d_x = self.conv_d(x_aug)
        d_x = d_x.view(N, self.num_subset, self.mid_out_channels, T, V_aug)
        y = torch.einsum('nkuv,nkctv->nkctu', A, d_x).contiguous()
        y = y.view(N, self.out_channels, T, V_aug)

        skel_edge_index = self.skel_edge_index.to(x.device)
        g_mat, beta = self.mpnn(x, joint, skel_edge_index)

        d_x_real = d_x[..., :V]
        y_edge = torch.einsum('nkuv,nkctv->nkctu', g_mat, d_x_real).contiguous()
        y_edge = y_edge.view(N, self.out_channels, T, V)

        y[..., :V] = y[..., :V] + beta * y_edge

        y = y[..., :V]
        x_real = x_aug[..., :V]

        y = self.bn(y)
        y = y + self.down(x_real)
        y = self.relu(y)
        return y, self.hyper_joint


class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super(TemporalConv, self).__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1),
            padding_mode='replicate'
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class MultiScale_TemporalConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        dilations=[1, 2, 3, 4],
        residual=True,
        residual_kernel_size=1
    ):
        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0
        self.num_branches = len(dilations) + 2
        branch_channels = out_channels // self.num_branches

        if type(kernel_size) == list:
            assert len(kernel_size) == len(dilations)
        else:
            kernel_size = [kernel_size] * len(dilations)

        self.branches = nn.ModuleList()
        for ks, dilation in zip(kernel_size, dilations):
            self.branches.append(nn.Sequential(
                nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                TemporalConv(branch_channels, branch_channels, kernel_size=ks, stride=stride, dilation=dilation),
            ))

        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_channels),
        ))

        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0, stride=(stride, 1)),
            nn.BatchNorm2d(branch_channels),
        ))

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels, kernel_size=residual_kernel_size, stride=stride)

        self.apply(weights_init)

    def forward(self, x):
        res = self.residual(x)
        out = torch.cat([b(x) for b in self.branches], dim=1)
        return out + res


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            padding_mode='replicate'
        )
        self.bn = nn.BatchNorm2d(out_channels)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        return self.bn(self.conv(x))


class TCN_GCN_unit(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_point,
        hyper_joints,
        A,
        stride=1,
        residual=True,
        kernel_size=5,
        dilations=[1, 2],
        hyper=True,
        num_subset=8,
        mp_topk=8,
        mp_rbf_k=16,
    ):
        super(TCN_GCN_unit, self).__init__()
        self.gcn1 = HYPERGC(
            in_channels, out_channels,
            vertex_nums=num_point,
            virtual_num=hyper_joints,
            A=A,
            hyper=hyper,
            num_subset=num_subset,
            mp_topk=mp_topk,
            mp_rbf_k=mp_rbf_k
        )
        self.tcn1 = MultiScale_TemporalConv(out_channels, out_channels, kernel_size=kernel_size, stride=stride, dilations=dilations, residual=False)
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x, joint=None):
        if joint is not None:
            T = x.size(2)
            if joint.size(2) > T:
                joint = joint[:, :, :T, :].contiguous()
            elif joint.size(2) < T:
                pad = torch.zeros((joint.size(0), 3, T - joint.size(2), joint.size(3)),
                                  device=joint.device, dtype=joint.dtype)
                joint = torch.cat([joint, pad], dim=2).contiguous()

        y, h_x = self.gcn1(x, joint=joint)
        y = self.relu(self.tcn1(y) + self.residual(x))
        return y, h_x


class Model(nn.Module):
    def __init__(
        self,
        num_class=60,
        num_point=25,
        num_person=2,
        graph=None,
        graph_args=dict(),
        in_channels=3,
        hyper_joints=3,
        drop_out=0,
        use_feature_hyper=True,
        mp_topk=8,
        mp_rbf_k=16,
    ):
        super(Model, self).__init__()
        if graph is None:
            raise ValueError("graph must be provided")

        Graph = import_class(graph)
        self.graph = Graph(hyper_joints, **graph_args)
        A = self.graph.A

        self.num_class = num_class
        self.num_point = num_point
        self.embedding_channels = 128
        self.num_subset = 8

        self.data_bn = nn.BatchNorm1d(num_person * self.embedding_channels * num_point)
        self.to_joint_embedding = nn.Linear(in_channels, self.embedding_channels)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_point, self.embedding_channels))
        self.tanh = nn.Tanh()

        hyper_flag = bool(use_feature_hyper)

        self.l1 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)
        self.l2 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)
        self.l3 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)

        self.l4 = TCN_GCN_unit(self.embedding_channels, self.embedding_channels * 2, num_point, hyper_joints, A, stride=2, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)
        self.l5 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)
        self.l6 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 2, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)

        self.l7 = TCN_GCN_unit(self.embedding_channels * 2, self.embedding_channels * 4, num_point, hyper_joints, A, stride=2, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)
        self.l8 = TCN_GCN_unit(self.embedding_channels * 4, self.embedding_channels * 4, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)
        self.l9 = TCN_GCN_unit(self.embedding_channels * 4, self.embedding_channels * 4, num_point, hyper_joints, A, hyper=hyper_flag, num_subset=self.num_subset, mp_topk=mp_topk, mp_rbf_k=mp_rbf_k)

        self.fc = nn.Linear(self.embedding_channels * 4, self.num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)

        self.drop_out = nn.Dropout(drop_out) if drop_out else (lambda x: x)

    def forward(self, x, joint=None):
        x_raw = x
        if joint is None:
            joint = x_raw[:, :3].contiguous()

        N, C, T, V, M = x.size()

        x = x.permute(0, 4, 2, 3, 1).contiguous()
        x = self.to_joint_embedding(x)
        x = x + self.pos_embedding[:, :self.num_point]
        x = self.tanh(x)
        x = x.permute(0, 1, 3, 4, 2).contiguous()

        x = x.view(N, M * V * self.embedding_channels, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, self.embedding_channels, T).permute(0, 1, 3, 4, 2).contiguous()

        x = x.view(N * M, self.embedding_channels, T, V)
        j = joint.permute(0, 4, 1, 2, 3).contiguous().view(N * M, 3, T, V)

        x, h1 = self.l1(x, joint=j)
        x1 = x
        x, h2 = self.l2(x, joint=j)
        x, h3 = self.l3(x + x1, joint=j)

        x, h4 = self.l4(x, joint=j)
        x4 = x
        x, h5 = self.l5(x, joint=j)
        x, h6 = self.l6(x + x4, joint=j)

        x, h7 = self.l7(x, joint=j)
        x7 = x
        x, h8 = self.l8(x, joint=j)
        x, h9 = self.l9(x + x7, joint=j)

        c_new = x.size(1)
        x = x.view(N, M, c_new, -1).mean(3).mean(1)
        x = self.drop_out(x)
        return self.fc(x), [h1, h2, h3, h4, h5, h6, h7, h8, h9]