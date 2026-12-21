"""Zero-shot foundation-model forecasts in the shared prediction format.

Chronos-Bolt (reads the fm_cache; no extra model calls):
  python -m models.fm_adapter.zeroshot bolt --data_dir <model_input> --cache <cache_dir>/<tag>

Chronos-2 (amazon/chronos-2; needs chronos-forecasting >= 2.0), cross-series attention:
  python -m models.fm_adapter.zeroshot chronos2 --data_dir <model_input> --group 64 --test_every 4

Outputs per anchor t and horizon h:
  reg  = median forecast of cong_score at t+h (clipped to [0,1])
  red  = median forecast of red_share at t+h
  prob = P(red_share_{t+h} >= THRESH), read off the 9 forecast quantiles of red_share through a
         piecewise-linear CDF (common.prob_exceed). Decision cut tuned on VAL (max F1), as for B.
Cells whose context is empty (no observation in the last L steps of the run) get the node's
train mean (models.data.compute_norm), exactly like the persistence baseline's fallback.

Chronos-2 grouping (--c2_mode group): nodes are ordered by BFS over the road graph and cut into
groups of G spatially close segments; each group is ONE multivariate item whose variates are
[cong_score of the G nodes ‖ red_share of the G nodes], so Chronos-2's group attention mixes
information across neighbouring roads (and between the two targets). --c2_mode univariate runs
every series independently.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .. import data as D
from .common import Logger, QLEV, bfs_order, context, load_mi, load_series, prob_exceed, save_run, select_anchors


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", choices=["bolt", "chronos2"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--cache", default=None, help="bolt: fm_cache folder")
    p.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "results"))
    p.add_argument("--run_name", default=None)
    p.add_argument("--thresh", type=float, default=0.2)
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--segments", default=None)
    p.add_argument("--force", action="store_true")
    # chronos-2
    p.add_argument("--c2_model", default="amazon/chronos-2")
    p.add_argument("--c2_mode", default="group", choices=["group", "univariate"])
    p.add_argument("--group", type=int, default=64)
    p.add_argument("--L", type=int, default=96)
    p.add_argument("--P_anchor", type=int, default=12)
    p.add_argument("--val_every", type=int, default=4)
    p.add_argument("--test_every", type=int, default=4)
    p.add_argument("--max_per_split", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=512, help="chronos-2 series per forward")
    p.add_argument("--node_subset", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    if a.run_name is None:
        if a.which == "bolt":
            tag = os.path.basename(os.path.normpath(a.cache or "bolt")).split("_L")[0]
            a.run_name = f"zs_{tag}"
        else:
            a.run_name = f"zs_chronos2_{a.c2_mode}" + (f"_g{a.group}" if a.c2_mode == "group" else "")
        if a.thresh != 0.2:
            a.run_name += f"_t{a.thresh:g}"
    return a


def to_preds(qc, qr, thresh, node_cong, node_red):
    """qc/qr (A,N,H,9) -> dict reg/red/prob (A,H,N); NaN (no context) -> node train mean."""
    qc = np.where(np.isfinite(qc), qc, node_cong[None, :, None, None])
    qr = np.where(np.isfinite(qr), qr, node_red[None, :, None, None])
    reg = np.clip(qc[..., 4], 0, 1).transpose(0, 2, 1)
    red = np.clip(qr[..., 4], 0, 1).transpose(0, 2, 1)
    prob = prob_exceed(qr, thresh).transpose(0, 2, 1)
    return {"reg": reg.astype(np.float16), "red": red.astype(np.float16), "prob": prob.astype(np.float16)}


def run_bolt(a, log):
    from .train_adapter import FMCache
    cache = FMCache(a.cache)
    sub = cache.meta.get("node_ids")
    mi = load_mi(a.data_dir, len(sub) if sub else 0, cache.meta.get("seed", 0), log)
    norm = D.compute_norm(mi, seed=0)
    out = {}
    for sp, code in (("val", 1), ("test", 2)):
        idx = np.nonzero(cache.split == code)[0]
        qc = np.asarray(cache.qc[idx], np.float32); qr = np.asarray(cache.qr[idx], np.float32)
        out[sp] = (cache.steps[idx], to_preds(qc, qr, a.thresh, norm.node_cong, norm.node_red))
    a.node_subset = len(sub) if sub else 0
    a.P_anchor = cache.meta.get("P_anchor", 12)
    info = {"fm": cache.meta["fm"], "L": cache.L, "n_params": 0, "zero_shot": True}
    return mi, out, info, f"zs_{cache.meta['fm'].split('/')[-1]}"


def run_chronos2(a, log):
    from chronos import BaseChronosPipeline
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mi = load_mi(a.data_dir, a.node_subset, a.seed, log)
    norm = D.compute_norm(mi, seed=0)
    pipe = BaseChronosPipeline.from_pretrained(a.c2_model, device_map=str(dev), dtype=torch.float32)
    cong, red = load_series(mi)
    anchors = select_anchors(mi, a.P_anchor, a.horizons, 1, a.val_every, a.test_every, a.max_per_split)
    N, G, Hmax = mi.N, a.group, max(a.horizons)
    order = bfs_order(mi.edge_index, N, a.seed)
    hsel = [h - 1 for h in a.horizons]
    out = {}
    t0 = time.time()
    for sp in ("val", "test"):
        A = anchors[sp]
        qc = np.full((len(A), N, len(a.horizons), 9), np.nan, np.float32); qr = qc.copy()
        for ai, t in enumerate(A):
            cc = context(cong, mi.run_index, t, a.L); cr = context(red, mi.run_index, t, a.L)
            if a.c2_mode == "group":
                items, members = [], []
                for g0 in range(0, N, G):
                    nodes = order[g0:g0 + G]
                    items.append(torch.from_numpy(np.concatenate([cc[nodes], cr[nodes]])))
                    members.append(nodes)
            else:
                items = [torch.from_numpy(row) for row in np.concatenate([cc, cr])]
                members = None
            nonempty = [i for i, it in enumerate(items) if torch.isfinite(it).any()]
            if nonempty:
                quants, _ = pipe.predict_quantiles([items[i] for i in nonempty], prediction_length=Hmax,
                                                   quantile_levels=QLEV, batch_size=a.batch_size)
            else:
                quants = []
            for i, q in zip(nonempty, quants):
                q = q.float().cpu().numpy()                         # (n_var, Hmax, 9)
                q = q[:, hsel]
                if a.c2_mode == "group":
                    nodes = members[i]; k = len(nodes)
                    qc[ai, nodes] = q[:k]; qr[ai, nodes] = q[k:]
                else:
                    if i < N:
                        qc[ai, i] = q[0]
                    else:
                        qr[ai, i - N] = q[0]
            # empty context -> NaN (fallback to node mean in to_preds)
            qc[ai, ~np.isfinite(cc).any(1)] = np.nan; qr[ai, ~np.isfinite(cr).any(1)] = np.nan
            if ai % 20 == 0:
                log(f"  {sp} {ai + 1}/{len(A)} anchors, {(time.time() - t0) / 60:.1f} min")
        out[sp] = (A, to_preds(qc, qr, a.thresh, norm.node_cong, norm.node_red))
    info = {"fm": a.c2_model, "L": a.L, "n_params": 0, "zero_shot": True, "c2_mode": a.c2_mode,
            "group": a.group if a.c2_mode == "group" else 1, "val_every": a.val_every, "test_every": a.test_every,
            "minutes": (time.time() - t0) / 60}
    return mi, out, info, f"zs_chronos2_{a.c2_mode}"


def main(argv=None):
    a = get_args(argv)
    run_dir = os.path.join(a.results_dir, a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "metrics.json")) and os.path.exists(os.path.join(run_dir, "test_preds.npz")) \
            and not a.force:
        print(f"{run_dir}/metrics.json exists; skipping (use --force)")
        return
    log = Logger(os.path.join(run_dir, "log.txt"))
    with open(os.path.join(run_dir, "args.json"), "w") as fh:
        json.dump(vars(a), fh, indent=1)
    mi, out, info, model_name = (run_bolt if a.which == "bolt" else run_chronos2)(a, log)
    (va, pv), (te, pt) = out["val"], out["test"]
    log(f"{model_name}: val anchors {len(va)}, test anchors {len(te)}")
    return save_run(a, mi, run_dir, a.results_dir, model_name, "none", te, va, pt, pv, info, log)


if __name__ == "__main__":
    main()
