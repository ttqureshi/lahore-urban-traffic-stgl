"""Write a small fake model_input/ with the real file layout (for tests and smoke runs).

  python -m models.make_synthetic --out <dir> --N 200 --T 600
Congestion follows a daily cycle plus diffusion along the directed graph, so
graph models have something to learn. ~25% of cells are masked (unknown).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import DEFAULT_FEATURES


def make(out, N=200, T=600, W=5, S=4, seed=0, with_timestamps=True, inclusive_split=False):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    # graph: ring-ish chain + random edges, ~1.75 edges per node
    src = np.r_[np.arange(N), rng.integers(0, N, int(0.75 * N))]
    dst = np.r_[(np.arange(N) + 1) % N, rng.integers(0, N, int(0.75 * N))]
    keep = src != dst
    ei = np.stack([src[keep], dst[keep]]).astype(np.int64)
    # irregular times, runs separated by gaps > 60 min
    gaps = rng.choice([15, 16, 17, 16, 16], T).astype(np.float32)
    breaks = rng.choice(np.arange(20, T - 20), 6, replace=False)
    gaps[breaks] = rng.integers(90, 600, len(breaks))
    t_min = np.cumsum(gaps) + 6 * 60
    seg = np.cumsum(gaps > 60)
    ts = np.datetime64("2025-06-11T00:00") + (t_min * 60).astype("timedelta64[s]")
    hour = (t_min / 60) % 24
    dow = ((t_min // (24 * 60)) + 2) % 7          # 2025-06-11 was a Wednesday (0=Mon)
    tf = np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                   np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], 1).astype(np.float32)
    base = rng.uniform(0, 0.3, N)
    peak = np.exp(-((hour - 9) ** 2) / 2) + np.exp(-((hour - 18.5) ** 2) / 3)
    c = np.zeros((T, N), np.float32)
    for t in range(T):
        prev = c[t - 1] if t else base
        nb = np.zeros(N); np.add.at(nb, ei[1], prev[ei[0]]); deg = np.bincount(ei[1], minlength=N) + 1e-9
        c[t] = np.clip(0.5 * prev + 0.3 * nb / deg + 0.25 * base * peak[t] * 3 + rng.normal(0, 0.05, N), 0, 1)
    X = np.full((T, N, 12), np.nan, np.float32)
    obs = rng.uniform(0.3, 1, (T, N))
    sev, hvy = np.clip(c - 0.6, 0, None) * obs, np.clip(c - 0.3, 0, 0.3) * obs
    mod = np.clip(c, 0, 0.3) * obs * 0.8
    free = np.clip(obs - mod - hvy - sev, 0, None)
    red = (hvy + sev) / obs
    X[..., 0], X[..., 1], X[..., 2], X[..., 3], X[..., 4] = obs, free, mod, hvy, sev
    X[..., 5], X[..., 6] = c, red
    X[..., 7] = np.roll(red, 1, 1); X[..., 8] = np.roll(red, -1, 1)
    X[..., 9], X[..., 10] = rng.uniform(0, 1, (T, N)), rng.uniform(0, 1, (T, N))
    X[..., 11] = rng.integers(0, 4, (T, N))
    mask = obs >= 0.5
    mask &= rng.uniform(size=(T, N)) > 0.1
    X[~mask] = np.where(rng.uniform(size=((~mask).sum(), 1)) < 0.7, np.nan, X[~mask])  # mostly NaN where masked
    X[rng.uniform(size=(T, N)) < 0.02, 7:9] = np.nan                                     # some NaN even if valid
    np.save(os.path.join(out, "X.npy"), X.astype(np.float16))
    np.save(os.path.join(out, "mask.npy"), mask)
    np.save(os.path.join(out, "segment_id.npy"), seg.astype(np.int64))
    np.save(os.path.join(out, "gap_before_min.npy"), gaps)
    nk = np.ones(N, bool); nk[rng.choice(N, max(1, N // 50), replace=False)] = False
    np.save(os.path.join(out, "node_keep.npy"), nk)
    np.save(os.path.join(out, "static.npy"), rng.normal(size=(N, S)).astype(np.float32))
    np.save(os.path.join(out, "time_feats.npy"), tf)
    np.save(os.path.join(out, "weather.npy"), rng.normal(size=(T, 32, W)).astype(np.float32))
    np.save(os.path.join(out, "seg_to_cell.npy"), rng.integers(0, 32, N).astype(np.int64))
    np.save(os.path.join(out, "edge_index.npy"), ei)
    np.save(os.path.join(out, "edge_weight_dist_m.npy"), rng.uniform(100, 900, ei.shape[1]).astype(np.float32))
    if with_timestamps:
        np.save(os.path.join(out, "timestamps.npy"), ts)
    a, b = int(0.7 * T), int(0.85 * T)
    if inclusive_split:
        split = {"train": {"start": 0, "end": a - 1}, "val": {"start": a, "end": b - 1}, "test": {"start": b, "end": T - 1}}
    else:
        split = {"train": [0, a], "val": [a, b], "test": [b, T]}
    with open(os.path.join(out, "split.json"), "w") as fh:
        json.dump(split, fh)
    with open(os.path.join(out, "features.json"), "w") as fh:
        json.dump({"features": DEFAULT_FEATURES, "time_feats": ["tod_sin", "tod_cos", "dow_sin", "dow_cos"]}, fh)
    rt = np.array(["motorway", "trunk", "primary", "secondary", "tertiary"])[rng.integers(0, 5, N)]
    np.save(os.path.join(out, "road_type.npy"), rt)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--N", type=int, default=200)
    p.add_argument("--T", type=int, default=600); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--W", type=int, default=5, help="weather variables (real data: 6)")
    p.add_argument("--S", type=int, default=4, help="static node features (real data: 12)")
    a = p.parse_args()
    print(make(a.out, a.N, a.T, W=a.W, S=a.S, seed=a.seed))
