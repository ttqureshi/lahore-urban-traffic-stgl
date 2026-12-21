"""Shared helpers for the FM + adapter experiments. Reuses Agent B's `models.data`.

Context windows (the "no run crossing / no leakage" contract)
-----------------------------------------------------------
For anchor t ("now") the foundation-model context is steps t-L+1 .. t of one
series (cong_score or red_share of one node). A context value is used only if
  * the step index is >= 0,
  * the step is in the SAME contiguous run as t (run_index equal), and
  * mask[step, node] is True and the value is finite.
Everything else is NaN, which Chronos masks (it never sees a filled value).
Only steps <= t are ever read, so there is no future leakage.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .. import data as D

QLEV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_mi(data_dir, node_subset=0, seed=0, log=print):
    mi = D.ModelInput(data_dir)   # X.npy or X_part_*.npy chunks (models.data.load_X)
    mi.node_ids = np.arange(mi.N)
    if node_subset and node_subset < mi.N:
        subset_nodes(mi, node_subset, seed)
        log(f"node subset: {mi.N} nodes, {mi.edge_index.shape[1]} edges")
    return mi


def load_series(mi, chunk=256):
    """cong_score and red_share as float32 (T,N); NaN where mask False, non-finite or node not kept."""
    T, N = mi.T, mi.N
    cong = np.empty((T, N), np.float32)
    red = np.empty((T, N), np.float32)
    keep = mi.node_keep[None]
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        x = np.asarray(mi.X[s:e], np.float32)
        m = np.asarray(mi.mask[s:e]) & keep
        cong[s:e] = np.where(m, x[..., mi.i_cong], np.nan)
        red[s:e] = np.where(m, x[..., mi.i_red], np.nan)
    return cong, red


def context(series, run_index, t, L):
    """(N, L) context ending at step t (inclusive). NaN outside t's run or before step 0."""
    idx = np.arange(t - L + 1, t + 1)
    ok = (idx >= 0)
    idx_c = np.clip(idx, 0, None)
    ok &= run_index[idx_c] == run_index[t]
    ctx = series[idx_c].T.copy()            # (N, L)
    ctx[:, ~ok] = np.nan
    return ctx


def select_anchors(mi, P_anchor, horizons, train_every=2, val_every=1, test_every=1, max_per_split=0):
    """Anchors per split, identical rule to models.data (so the test set equals Agent B's at every=1)."""
    out = {}
    for sp, ev in (("train", train_every), ("val", val_every), ("test", test_every)):
        a = mi.anchors(sp, P_anchor, horizons, every=max(1, ev))
        if max_per_split and len(a) > max_per_split:
            a = a[np.linspace(0, len(a) - 1, max_per_split).round().astype(int)]
        out[sp] = a
    return out


def bfs_order(edge_index, N, seed=0):
    """Node order in which graph neighbours are close (BFS over the undirected road graph)."""
    src, dst = edge_index
    nbr = [[] for _ in range(N)]
    for a, b in zip(src.tolist(), dst.tolist()):
        nbr[a].append(b); nbr[b].append(a)
    seen = np.zeros(N, bool); order = []
    for start in np.random.default_rng(seed).permutation(N):
        if seen[start]:
            continue
        q = [int(start)]; seen[start] = True
        while q:
            u = q.pop(0); order.append(u)
            for v in nbr[u]:
                if not seen[v]:
                    seen[v] = True; q.append(v)
    return np.asarray(order, np.int64)


def prob_exceed(q, th):
    """P(Y >= th) from 9 quantiles (levels 0.1..0.9, last axis) via a piecewise-linear CDF.

    Tails: 0.05 / 0.95. Ties (all quantiles on one side) are broken by the median distance,
    so ranking metrics (AUROC/AUPRC) stay informative.
    """
    q = np.sort(np.asarray(q, np.float32), axis=-1)
    F = np.full(q.shape[:-1], 0.95, np.float32)
    F[th <= q[..., 0]] = 0.05
    for j in range(8):
        lo, hi = q[..., j], q[..., j + 1]
        sel = (th > lo) & (th <= hi)
        F[sel] = QLEV[j] + 0.1 * ((th - lo[sel]) / np.maximum(hi[sel] - lo[sel], 1e-6))
    p = 1.0 - F + 1e-3 * np.tanh(q[..., 4] - th)
    return np.clip(p, 0, 1)


def save_run(a, mi, run_dir, results_dir, model_name, graph_name, te_anch, va_anch, pt, pv, info, log,
             default_cut=0.5):
    """Tune cuts on VAL (max F1 per horizon), write the shared test_preds.npz with Agent B's
    models.evaluate.save_preds, and score it with models.evaluate.evaluate_run (same masks/metrics)."""
    from ..evaluate import evaluate_run, save_preds
    from ..metrics import best_f1_threshold, gather_feature
    H = list(a.horizons)
    keep = mi.node_keep[None]
    tuned = []
    for hi, h in enumerate(H):
        if len(va_anch):
            y = gather_feature(mi.X, va_anch + h, mi.i_red)
            v = np.asarray(mi.mask[va_anch + h]) & np.isfinite(y) & keep
        else:
            y, v = None, np.zeros((0, mi.N), bool)
        tuned.append(float(best_f1_threshold(y[v] >= a.thresh, pv["prob"][:, hi][v].astype(np.float32)))
                     if v.any() else float(default_cut))
    log(f"val-tuned cuts {tuned}")
    meta = {"run_name": a.run_name, "model": model_name, "adj": graph_name, "thresh": a.thresh,
            "seed": getattr(a, "seed", 0), "P": getattr(a, "P_anchor", 12),
            "train_frac": getattr(a, "train_frac", 1.0), "no_pos_feats": bool(getattr(a, "no_pos_feats", False)),
            "node_subset": getattr(a, "node_subset", 0), "data_dir": os.path.abspath(a.data_dir),
            "cuts": tuned, "default_cut": float(default_cut), "anchor_convention": "t_index = last input step",
            **{k: v for k, v in info.items() if k != "history"}}
    if getattr(a, "node_subset", 0):
        meta["node_ids"] = np.asarray(mi.node_ids).tolist()
    if "history" in info:
        with open(os.path.join(run_dir, "history.json"), "w") as fh:
            json.dump(info["history"], fh, indent=1, default=float)
    save_preds(run_dir, te_anch, H, pt["reg"], pt["prob"], pt["red"], meta)
    return evaluate_run(run_dir, mi=mi, segments=getattr(a, "segments", None))


# --------------------------------------------------------------- small utilities
# (copied from models.train so this package does not break when train.py is refactored)
def seed_all(s):
    import random
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class Logger:
    def __init__(self, path):
        self.path = path

    def __call__(self, *msg):
        import time
        s = time.strftime("%H:%M:%S ") + " ".join(str(m) for m in msg)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def to_dev(b, dev):
    import torch
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def subset_nodes(mi, K, seed=0):
    """Restrict ModelInput in place to a connected-ish set of K nodes (BFS on the road graph)."""
    src, dst = mi.edge_index
    nbr = [[] for _ in range(mi.N)]
    for x, y in zip(src.tolist(), dst.tolist()):
        nbr[x].append(y); nbr[y].append(x)
    rng = np.random.default_rng(seed)
    seen, order = set(), []
    while len(order) < K:
        start = int(rng.integers(mi.N))
        if start in seen:
            continue
        q = [start]; seen.add(start)
        while q and len(order) < K:
            u = q.pop(0); order.append(u)
            for v in nbr[u]:
                if v not in seen:
                    seen.add(v); q.append(v)
    idx = np.sort(np.asarray(order[:K]))
    remap = -np.ones(mi.N, np.int64); remap[idx] = np.arange(K)
    keep_e = (remap[src] >= 0) & (remap[dst] >= 0)
    mi.X = np.asarray(mi.X[:, idx]); mi.mask = np.asarray(mi.mask[:, idx])
    mi.static, mi.seg_to_cell, mi.node_keep = mi.static[idx], mi.seg_to_cell[idx], mi.node_keep[idx]
    mi.edge_index = np.stack([remap[src[keep_e]], remap[dst[keep_e]]])
    if mi.edge_dist is not None:
        mi.edge_dist = mi.edge_dist[keep_e]
    mi.N = K
    mi.node_ids = idx
    return idx
