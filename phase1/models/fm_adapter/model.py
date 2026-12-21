"""Adapter on top of frozen Chronos-Bolt outputs.

  TIME   rep (N, 2k)  --LayerNorm-Linear-->  128
  NOW    features at t (F dyn + finite flags + mask + time + weather + gap + static) --MLP--> 64
  FM     quantiles 0.1/0.5/0.9 of cong_score at +1,+2,+4 (9) [+ same for red_share (9)] + has_fm + nobs/L
  FUSE   z = Linear([time 128 ‖ now 64 ‖ FM]) -> 128, GELU, LayerNorm
  SPACE  3 x relational GATv2 layer (4 heads, edge_attr = standardised dist_m):
           downstream relation: messages along REVERSED edges (node hears the segments it drives INTO)
           upstream   relation: messages along edges          (node hears the segments that feed it)
           learned    relation (--graph learned/both): kNN (k=8) on cosine similarity of learnable node
                      embeddings, recomputed every epoch; edge_attr = the (differentiable) similarity
         sum over relations -> dropout -> residual -> LayerNorm. Edge dropout 0.1 in training.
         --adapter mlp: same layer count and ~same parameters, but each relation's conv is replaced by
         a per-node 2-layer MLP (no message passing).
  HEADS  per horizon h:
         score  y_h = FM_median_h(cong) + delta_h            (residual correction; clipped to [0,1] at output)
         red    r_h = FM_median_h(red)  + delta_red_h         (aux., allows re-scoring at other thresholds)
         logit  3 state heads chosen by the OBSERVED state at t: free-now -> P(emerge),
                congested-now -> P(persist), unknown-now -> plain P(congested at t+h)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATv2Conv
    from torch_geometric.utils import dropout_edge
    HAVE_PYG = True
except Exception:  # pragma: no cover
    HAVE_PYG = False


class RelGATLayer(nn.Module):
    def __init__(self, dim, relations, heads=4, dropout=0.1, edge_dim=1, mode="gat"):
        super().__init__()
        self.mode, self.relations = mode, list(relations)
        if mode == "gat":
            self.convs = nn.ModuleDict({r: GATv2Conv(dim, dim // heads, heads=heads, edge_dim=edge_dim,
                                                     add_self_loops=False, dropout=dropout)
                                        for r in self.relations})
        else:  # same budget, no message passing
            self.convs = nn.ModuleDict({r: nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
                                        for r in self.relations})
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, graphs):
        msg = 0
        for r in self.relations:
            if self.mode == "gat":
                ei, ea = graphs[r]
                msg = msg + self.convs[r](h, ei, ea)
            else:
                msg = msg + self.convs[r](h)
        return self.norm(h + self.drop(F.gelu(msg)))


class FMAdapter(nn.Module):
    def __init__(self, N, in_now, rep_dim, n_fm, H, edge_index, edge_dist, adapter="gat", graph="map",
                 hidden=128, now_dim=64, layers=3, heads=4, dropout=0.1, edge_drop=0.1, knn=8, emb_dim=16,
                 use_rep=True):
        super().__init__()
        if adapter == "gat" and not HAVE_PYG:
            raise ImportError("torch_geometric is required for --adapter gat")
        self.N, self.H, self.adapter, self.graph = N, H, adapter, graph
        self.edge_drop, self.knn, self.use_rep = edge_drop, knn, use_rep
        self.now = nn.Sequential(nn.Linear(in_now, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, now_dim))
        self.time = nn.Sequential(nn.LayerNorm(rep_dim), nn.Linear(rep_dim, hidden)) if use_rep else None
        self.fuse = nn.Sequential(nn.Linear((hidden if use_rep else 0) + now_dim + n_fm, hidden), nn.GELU(),
                                  nn.LayerNorm(hidden))
        rels = []
        if graph in ("map", "both"):
            rels += ["down", "up"]
        if graph in ("learned", "both"):
            rels += ["learned"]
            self.node_emb = nn.Parameter(torch.randn(N, emb_dim) * 0.1)
            self.register_buffer("knn_index", torch.zeros(2, 0, dtype=torch.long))
        self.relations = rels
        self.layers = nn.ModuleList([RelGATLayer(hidden, rels, heads, dropout, 1, adapter) for _ in range(layers)])
        ei = torch.as_tensor(edge_index, dtype=torch.long)
        d = torch.as_tensor(edge_dist, dtype=torch.float32) if edge_dist is not None else torch.ones(ei.shape[1])
        d = ((d - d.mean()) / (d.std() + 1e-6))[:, None]
        self.register_buffer("ei", ei)
        self.register_buffer("ea", d)
        self.head_delta = nn.Linear(hidden, H)
        self.head_red = nn.Linear(hidden, H)
        self.head_logit = nn.Linear(hidden, 3 * H)        # [free-now | congested-now | unknown-now] x H
        nn.init.zeros_(self.head_delta.weight); nn.init.zeros_(self.head_delta.bias)
        nn.init.zeros_(self.head_red.weight); nn.init.zeros_(self.head_red.bias)
        self._cache = {}

    # ------------------------------------------------------------- graphs
    @torch.no_grad()
    def refresh_learned_graph(self):
        """kNN (k) on cosine similarity of node embeddings; call once per epoch."""
        if "learned" not in self.relations:
            return
        e = F.normalize(self.node_emb.detach(), dim=1)
        rows = []
        for s in range(0, self.N, 2048):
            sim = e[s:s + 2048] @ e.T
            sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -2   # no self edge
            rows.append(sim.topk(min(self.knn, self.N - 1), dim=1).indices)
        nb = torch.cat(rows)                                       # (N,k): receiver i hears nb[i]
        dst = torch.arange(self.N, device=nb.device)[:, None].expand_as(nb)
        self.knn_index = torch.stack([nb.reshape(-1), dst.reshape(-1)])

    def _batched(self, ei, B):
        E = ei.shape[1]
        off = (torch.arange(B, device=ei.device) * self.N).repeat_interleave(E)
        return ei.repeat(1, B) + off

    def graphs(self, B):
        g = {}
        if "down" in self.relations:
            ei = self._batched(self.ei, B); ea = self.ea.repeat(B, 1)
            up_ei, up_ea, down_ei, down_ea = ei, ea, ei.flip(0), ea
            if self.training and self.edge_drop > 0:
                k1 = torch.rand(ei.shape[1], device=ei.device) >= self.edge_drop
                k2 = torch.rand(ei.shape[1], device=ei.device) >= self.edge_drop
                up_ei, up_ea, down_ei, down_ea = ei[:, k1], ea[k1], ei.flip(0)[:, k2], ea[k2]
            g["up"] = (up_ei, up_ea)          # src -> dst: dst hears the segment feeding it
            g["down"] = (down_ei, down_ea)    # dst -> src: src hears the segment it drives into
        if "learned" in self.relations:
            if self.knn_index.shape[1] == 0:
                self.refresh_learned_graph()
            e = F.normalize(self.node_emb, dim=1)
            ki = self.knn_index
            sim = (e[ki[0]] * e[ki[1]]).sum(1, keepdim=True)        # differentiable edge attribute
            ei = self._batched(ki, B); ea = sim.repeat(B, 1)
            if self.training and self.edge_drop > 0:
                k = torch.rand(ei.shape[1], device=ei.device) >= self.edge_drop
                ei, ea = ei[:, k], ea[k]
            g["learned"] = (ei, ea)
        return g

    # ------------------------------------------------------------ forward
    def forward(self, now_x, rep, fm, fm_med_c, fm_med_r, state):
        """now_x (B,N,in_now) rep (B,N,R) fm (B,N,n_fm) fm_med_* (B,H,N) state (B,N) in {0 free,1 cong,2 unk}."""
        B, N, _ = now_x.shape
        parts = []
        if self.use_rep:
            parts.append(self.time(rep))
        parts += [self.now(now_x), fm]
        z = self.fuse(torch.cat(parts, -1)).reshape(B * N, -1)
        g = self.graphs(B) if self.adapter == "gat" else None
        for layer in self.layers:
            z = layer(z, g)
        z = z.reshape(B, N, -1)
        delta = self.head_delta(z).permute(0, 2, 1)                    # (B,H,N)
        dred = self.head_red(z).permute(0, 2, 1)
        lg = self.head_logit(z).reshape(B, N, 3, self.H)                # (B,N,3,H)
        idx = state.long().clamp(0, 2)[:, :, None, None].expand(B, N, 1, self.H)
        logit = lg.gather(2, idx).squeeze(2).permute(0, 2, 1)          # (B,H,N)
        return {"reg": fm_med_c + delta, "red": fm_med_r + dred, "logit": logit}


def focal_bce(logit, label, valid, gamma=2.0, w_pos=1.0, w_neg=1.0):
    """Masked focal binary cross-entropy with class weights. Reads targets only where valid."""
    if valid.sum() == 0:
        return logit.sum() * 0.0
    x, y = logit[valid].float(), label[valid].float()
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    w = y * w_pos + (1 - y) * w_neg
    return (w * (1 - pt) ** gamma * ce).sum() / w.sum().clamp_min(1e-6) * 4.0   # x4 ~ keeps scale near BCE


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
