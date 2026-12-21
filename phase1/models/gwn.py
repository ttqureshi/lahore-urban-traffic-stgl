"""Graph WaveNet, re-implemented in PyTorch following the official code.

Wu, Z., Pan, S., Long, G., Jiang, J., Zhang, C. "Graph WaveNet for Deep
Spatial-Temporal Graph Modeling", IJCAI 2019. Official code (MIT licence):
https://github.com/nnzhan/Graph-WaveNet . The layer structure (gated dilated TCN,
skip connections, diffusion GCN with order K, adaptive adjacency
softmax(relu(E1 E2))) follows that repository. Changes for our setting:
* the road graph is used as SPARSE forward/backward transition matrices
  (P_f = D_out^-1 A, P_b = D_in^-1 A^T, via index_add), because N=4,577;
* ``adj`` selects the ablation: none (time only, 1x1 conv instead of GCN),
  map (P_f, P_b), adaptive (learned only), both (P_f, P_b, adaptive);
* the adaptive matrix is dense N x N as in the paper (a matmul; cheap on GPU);
* the output head predicts, for each horizon, cong_score, red_share and a
  congestion logit (3*H channels).

Also contains a small STGCN-style model (Yu et al., IJCAI 2018) as an extra graph model.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def transition_edges(edge_index, edge_weight, N):
    """Returns [(src, dst, w_fwd), (src', dst', w_bwd)] for x'_dst = sum_src P[src,dst] x_src."""
    src, dst = edge_index
    w = np.ones(len(src), np.float32) if edge_weight is None else np.asarray(edge_weight, np.float32)
    out = []
    for a, b in ((src, dst), (dst, src)):           # forward: along traffic; backward: reversed edges
        deg = np.bincount(a, weights=w, minlength=N)
        wn = w / np.maximum(deg[a], 1e-12)          # row-normalise by source degree
        out.append((torch.as_tensor(a, dtype=torch.long), torch.as_tensor(b, dtype=torch.long),
                    torch.as_tensor(wn, dtype=torch.float32)))
    return out


def sparse_nconv(x, src, dst, w):
    """x: (B,C,N,L). out[:,:,d] = sum_{e: dst_e=d} w_e * x[:,:,src_e]."""
    B, C, N, L = x.shape
    xt = x.permute(2, 0, 1, 3).reshape(N, B * C * L)          # node-major: index_add over dim 0 is fast
    msg = xt.index_select(0, src) * w.to(x.dtype).unsqueeze(1)
    out = torch.zeros_like(xt).index_add_(0, dst, msg)
    return out.view(N, B, C, L).permute(1, 2, 0, 3)


def dense_nconv(x, A):
    return torch.einsum("ncvl,vw->ncwl", x, A.to(x.dtype)).contiguous()


class DiffusionGCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len, order=2):
        super().__init__()
        self.mlp = nn.Conv2d(c_in * (order * support_len + 1), c_out, 1)
        self.dropout, self.order = dropout, order

    def forward(self, x, supports):
        out = [x]
        for s in supports:
            f = (lambda z, s=s: dense_nconv(z, s)) if torch.is_tensor(s) else \
                (lambda z, s=s: sparse_nconv(z, *s))
            x1 = f(x)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = f(x1)
                out.append(x1)
        h = self.mlp(torch.cat(out, 1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, adj="both", edge_index=None, edge_weight=None,
                 residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512,
                 blocks=4, layers=2, kernel_size=2, dropout=0.3, apt_dim=10, order=2):
        super().__init__()
        assert adj in ("none", "map", "adaptive", "both")
        self.adj, self.blocks, self.layers, self.dropout = adj, blocks, layers, dropout
        self.use_map = adj in ("map", "both")
        self.use_adp = adj in ("adaptive", "both")
        self.gcn = adj != "none"
        self._edges = []
        if self.use_map:
            for i, (s, d, w) in enumerate(transition_edges(edge_index, edge_weight, num_nodes)):
                self.register_buffer(f"src{i}", s); self.register_buffer(f"dst{i}", d)
                self.register_buffer(f"w{i}", w)
                self._edges.append(i)
        if self.use_adp:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, apt_dim))
            self.nodevec2 = nn.Parameter(torch.randn(apt_dim, num_nodes))
        n_sup = 2 * self.use_map + self.use_adp
        self.start_conv = nn.Conv2d(in_dim, residual_channels, 1)
        self.filter_convs, self.gate_convs = nn.ModuleList(), nn.ModuleList()
        self.skip_convs, self.bn = nn.ModuleList(), nn.ModuleList()
        self.gconv, self.residual_convs = nn.ModuleList(), nn.ModuleList()
        rf = 1
        for _ in range(blocks):
            scope, d = kernel_size - 1, 1
            for _ in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=d))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=d))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, 1))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                if self.gcn:
                    self.gconv.append(DiffusionGCN(dilation_channels, residual_channels, dropout, n_sup, order))
                else:
                    self.residual_convs.append(nn.Conv2d(dilation_channels, residual_channels, 1))
                d *= 2
                rf += scope
                scope *= 2
        self.receptive_field = rf
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, 1)
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, 1)

    def supports(self):
        sup = [(getattr(self, f"src{i}"), getattr(self, f"dst{i}"), getattr(self, f"w{i}")) for i in self._edges]
        if self.use_adp:
            # dense N x N (21 M entries), as in the official code; a matmul, cheap on GPU
            sup.append(F.softmax(F.relu(self.nodevec1 @ self.nodevec2).float(), dim=1))
        return sup

    def forward(self, inp):
        """inp: (B,P,N,C) -> (B,out_dim,N)."""
        x = inp.permute(0, 3, 2, 1)                      # (B,C,N,L)
        if x.size(3) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(3), 0, 0, 0))
        x = self.start_conv(x)
        skip = 0
        sup = self.supports() if self.gcn else None
        for i in range(self.blocks * self.layers):
            residual = x
            x = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))
            s = self.skip_convs[i](x)
            skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)
            x = self.gconv[i](x, sup) if self.gcn else self.residual_convs[i](x)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        return self.end_conv_2(x)[..., -1]               # (B,out_dim,N)


class STGCN(nn.Module):
    """Compact STGCN-style model (Yu, Yin, Zhu, IJCAI 2018): two ST-blocks of
    gated temporal conv -> graph conv (1-hop forward+backward road transitions) -> gated temporal conv."""

    def __init__(self, num_nodes, in_dim, out_dim, edge_index, edge_weight=None, hidden=64, P=12, dropout=0.1):
        super().__init__()
        for i, (s, d, w) in enumerate(transition_edges(edge_index, edge_weight, num_nodes)):
            self.register_buffer(f"src{i}", s); self.register_buffer(f"dst{i}", d); self.register_buffer(f"w{i}", w)
        self.inp = nn.Conv2d(in_dim, hidden, 1)
        self.blocks = nn.ModuleList()
        L = P
        for _ in range(2):
            self.blocks.append(nn.ModuleDict({
                "t1": nn.Conv2d(hidden, 2 * hidden, (1, 3)),
                "g": nn.Conv2d(3 * hidden, hidden, 1),
                "t2": nn.Conv2d(hidden, 2 * hidden, (1, 3)),
                "ln": nn.LayerNorm(hidden),
            }))
            L -= 4
        self.out = nn.Sequential(nn.Conv2d(hidden, hidden, (1, L)), nn.ReLU(), nn.Conv2d(hidden, out_dim, 1))
        self.dropout = dropout

    def forward(self, inp):
        x = self.inp(inp.permute(0, 3, 2, 1))
        sup = [(getattr(self, f"src{i}"), getattr(self, f"dst{i}"), getattr(self, f"w{i}")) for i in range(2)]
        for b in self.blocks:
            a, g = b["t1"](x).chunk(2, 1); x = a * torch.sigmoid(g)
            x = F.relu(b["g"](torch.cat([x] + [sparse_nconv(x, *s) for s in sup], 1)))
            a, g = b["t2"](x).chunk(2, 1); x = a * torch.sigmoid(g)
            x = b["ln"](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            x = F.dropout(x, self.dropout, self.training)
        return self.out(x)[..., -1]
