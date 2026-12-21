"""DCRNN: Diffusion Convolutional Recurrent Neural Network.

Li, Y., Yu, R., Shahabi, C., Liu, Y. "Diffusion Convolutional Recurrent Neural
Network: Data-Driven Traffic Forecasting", ICLR 2018 (official code MIT:
https://github.com/liyaguang/DCRNN ; PyTorch port https://github.com/chnsh/DCRNN_PyTorch).

Re-implemented compactly: DCGRU cells (GRU whose matrix products are K-step
bidirectional diffusion convolutions over the directed road graph, using the
forward and backward random-walk transitions), a stacked encoder over the P input
steps and a stacked decoder rolled out for max(H) steps. The decoder is fed its
own previous output (no teacher forcing / scheduled sampling, for simplicity).
Output channels per horizon: cong_score, red_share, congestion logit.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .gwn import transition_edges


def _sp(x, src, dst, w):
    """x: (B,N,C) -> (B,N,C), out[:, d] = sum_e w_e x[:, src_e] for dst_e = d."""
    B, N, C = x.shape
    xt = x.transpose(0, 1).reshape(N, B * C)                  # node-major: index_add over dim 0 is fast
    msg = xt.index_select(0, src) * w.to(x.dtype).unsqueeze(1)
    return torch.zeros_like(xt).index_add_(0, dst, msg).view(N, B, C).transpose(0, 1)


class DiffConv(nn.Module):
    def __init__(self, c_in, c_out, n_sup=2, K=2):
        super().__init__()
        self.K = K
        self.lin = nn.Linear(c_in * (n_sup * K + 1), c_out)

    def forward(self, x, sup):
        xs = [x]
        for s in sup:
            x0, x1 = x, _sp(x, *s)
            xs.append(x1)
            for _ in range(2, self.K + 1):         # Chebyshev-like recursion as in the official code
                x2 = 2 * _sp(x1, *s) - x0
                xs.append(x2)
                x0, x1 = x1, x2
        return self.lin(torch.cat(xs, -1))


class DCGRUCell(nn.Module):
    def __init__(self, c_in, hidden, K=2):
        super().__init__()
        self.hidden = hidden
        self.ru = DiffConv(c_in + hidden, 2 * hidden, 2, K)
        self.c = DiffConv(c_in + hidden, hidden, 2, K)
        nn.init.constant_(self.ru.lin.bias, 1.0)

    def forward(self, x, h, sup):
        r, u = torch.sigmoid(self.ru(torch.cat([x, h], -1), sup)).chunk(2, -1)
        c = torch.tanh(self.c(torch.cat([x, r * h], -1), sup))
        return u * h + (1 - u) * c


class DCRNN(nn.Module):
    def __init__(self, num_nodes, in_dim, horizons, edge_index, edge_weight=None, hidden=64, layers=2, K=2):
        super().__init__()
        self.horizons = list(horizons)
        self.steps = max(self.horizons)
        for i, (s, d, w) in enumerate(transition_edges(edge_index, edge_weight, num_nodes)):
            self.register_buffer(f"src{i}", s); self.register_buffer(f"dst{i}", d); self.register_buffer(f"w{i}", w)
        self.enc = nn.ModuleList([DCGRUCell(in_dim if l == 0 else hidden, hidden, K) for l in range(layers)])
        self.dec = nn.ModuleList([DCGRUCell(3 if l == 0 else hidden, hidden, K) for l in range(layers)])
        self.proj = nn.Linear(hidden, 3)
        self.hidden = hidden

    def forward(self, inp):
        """inp: (B,P,N,C) -> (B,3H,N) ordered [reg h..., red h..., logit h...]."""
        B, P, N, _ = inp.shape
        sup = [(getattr(self, f"src{i}"), getattr(self, f"dst{i}"), getattr(self, f"w{i}")) for i in range(2)]
        hs = [inp.new_zeros(B, N, self.hidden) for _ in self.enc]
        for t in range(P):
            x = inp[:, t]
            for l, cell in enumerate(self.enc):
                hs[l] = cell(x, hs[l], sup)
                x = hs[l]
        y = inp.new_zeros(B, N, 3)
        outs = []
        for _ in range(self.steps):
            x = y
            for l, cell in enumerate(self.dec):
                hs[l] = cell(x, hs[l], sup)
                x = hs[l]
            y = self.proj(x)
            outs.append(y)
        sel = torch.stack([outs[h - 1] for h in self.horizons], 1)    # (B,H,N,3)
        return sel.permute(0, 3, 1, 2).reshape(B, 3 * len(self.horizons), N)
