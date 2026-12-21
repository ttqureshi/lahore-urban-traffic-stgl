"""Train + evaluate one model. One script, ``--model`` selects it.

  python -m models.train --model persistence --data_dir <model_input>
  python -m models.train --model hist_avg    --data_dir <model_input>
  python -m models.train --model gwn --adj both --data_dir <model_input>   # adj: none|map|adaptive|both
  python -m models.train --model dcrnn        --data_dir <model_input>   # DCRNN (Li et al., ICLR 2018)
  python -m models.train --model stgcn        --data_dir <model_input>   # optional extra
  flags: --train_frac 0.05/0.1/0.25/1 (little-data curve), --no_pos_feats (drop features 7-11)

Task: from the last P=12 steps predict, at horizons H={1,2,4} steps,
(a) cong_score (regression, masked MAE) and (b) congested = red_share >= THRESH
(masked BCE); plus an auxiliary red_share regression (masked MAE) so saved
predictions can be re-scored at another threshold (models/evaluate.py).
Loss = MAE(cong) + red_weight*MAE(red) + bce_weight*BCE, on target cells with
mask True (and finite, and node_keep) ONLY. Targets are never filled.

Input NaN handling (documented): input features are standardised with train
statistics, NaN -> 0, and 12 "is finite" flags + the mask channel are appended.

Resumable: the run folder holds ckpt_last.pt (written every epoch) and
ckpt_best.pt; re-running the same command continues where it stopped. Seeds
are fixed; epoch e shuffles with seed+e, so a resumed run sees the same order.
Outputs: <results_dir>/<run_name>/{test_preds.npz (shared format, see evaluate.py), metrics.json, log.txt, args.json}
and a row appended to <results_dir>/summary.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from . import data as D
from .baselines import HistAvg, persistence_predict
from .gwn import GraphWaveNet, STGCN
from .dcrnn import DCRNN
from .evaluate import evaluate_run, save_preds
from .metrics import best_f1_threshold, combined_loss, gather_feature


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=["persistence", "hist_avg", "gwn", "dcrnn", "stgcn"])
    p.add_argument("--adj", default="both", choices=["none", "map", "adaptive", "both"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    p.add_argument("--run_name", default=None)
    p.add_argument("--segments", default=None, help="segments.parquet for road_type breakdown")
    p.add_argument("--thresh", type=float, default=0.2, help="congested = red_share >= thresh")
    p.add_argument("--P", type=int, default=12)
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="use only this chronological prefix of the train split (little-data curve: 0.05/0.1/0.25/1)")
    p.add_argument("--no_pos_feats", action="store_true",
                   help="position ablation: drop input features 7-11 (down_red, up_red, red_from_frac, red_to_frac, n_red_runs)")
    p.add_argument("--no_weather", action="store_true",
                   help="weather ablation: drop the weather input channels (nothing else changes)")
    # optimisation
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--max_epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--time_budget_min", type=float, default=80.0, help="cumulative training minutes (over resumes)")
    p.add_argument("--max_train_batches", type=int, default=0, help="batches per epoch (0 = full pass)")
    p.add_argument("--max_val_batches", type=int, default=0)
    p.add_argument("--bce_weight", type=float, default=1.0)
    p.add_argument("--red_weight", type=float, default=0.5)
    p.add_argument("--pos_weight", type=float, default=5.0,
                   help="BCE weight of the positive (congested) class; base rate is ~2%%. 1 = unweighted")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--in_memory", action="store_true", help="load X fully in RAM (needs ~1.2 GB)")
    p.add_argument("--device", default=None)
    # model
    p.add_argument("--edge_weight", default="binary", choices=["binary", "dist"])
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--skip", type=int, default=256)
    p.add_argument("--end", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--apt_dim", type=int, default=10)
    p.add_argument("--rnn_hidden", type=int, default=64, help="DCRNN hidden units")
    p.add_argument("--rnn_layers", type=int, default=2)
    p.add_argument("--no_residual", action="store_true", help="do not add last-observed value to regression heads")
    # misc
    p.add_argument("--node_subset", type=int, default=0, help="smoke test: keep a connected subset of K nodes")
    p.add_argument("--max_eval_anchors", type=int, default=0, help="smoke test: cap val/test anchors")
    p.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    a = p.parse_args(argv)
    if a.run_name is None:
        a.run_name = {"gwn": f"gwn_{a.adj}", "stgcn": "stgcn", "dcrnn": "dcrnn"}.get(a.model, a.model)
        if a.train_frac < 1:
            a.run_name += f"_tf{a.train_frac:g}"
        if a.no_pos_feats:
            a.run_name += "_nopos"
        if a.no_weather:
            a.run_name += "_nowx"
        if a.thresh != 0.2:
            a.run_name += f"_t{a.thresh:g}"
        if a.model not in ("persistence", "hist_avg"):
            a.run_name += f"_s{a.seed}"
    a.eval_batch_size = a.eval_batch_size or a.batch_size
    return a


POS_FEATS = (7, 8, 9, 10, 11)   # down_red, up_red, red_from_frac, red_to_frac, n_red_runs


# ------------------------------------------------------------------ helpers
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class Logger:
    def __init__(self, path):
        self.path = path

    def __call__(self, *msg):
        s = time.strftime("%H:%M:%S ") + " ".join(str(m) for m in msg)
        print(s, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def subset_nodes(mi, K, seed=0):
    """Restrict ModelInput in place to a connected-ish set of K nodes (BFS on the road graph)."""
    src, dst = mi.edge_index
    nbr = [[] for _ in range(mi.N)]
    for a, b in zip(src, dst):
        nbr[a].append(b); nbr[b].append(a)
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
    mi.X = np.asarray(mi.X[:, idx])
    mi.mask = np.asarray(mi.mask[:, idx])
    mi.static, mi.seg_to_cell, mi.node_keep = mi.static[idx], mi.seg_to_cell[idx], mi.node_keep[idx]
    mi.edge_index = np.stack([remap[src[keep_e]], remap[dst[keep_e]]])
    if mi.edge_dist is not None:
        mi.edge_dist = mi.edge_dist[keep_e]
    mi.N = K
    mi.node_ids = idx
    return idx


class Forecaster(nn.Module):
    """FeatureBuilder + core network -> dict(reg, red, logit) each (B,H,N)."""

    def __init__(self, fb, core, H, residual=True):
        super().__init__()
        self.fb, self.core, self.H, self.residual = fb, core, H, residual

    def forward(self, b):
        x = self.fb.inputs(b)                                       # (B,P,N,C)
        c, hc, r, hr = self.fb.last_observed(b)                     # (B,N)
        B, P, N, _ = x.shape
        last = torch.stack([c, hc.float(), r, hr.float()], -1)[:, None].expand(B, P, N, 4)
        out = self.core(torch.cat([x, last], -1)).float()         # (B,3H,N)
        H = self.H
        reg, red, logit = out[:, :H], out[:, H:2 * H], out[:, 2 * H:]
        if self.residual:
            reg = reg + c[:, None]; red = red + r[:, None]
        return {"reg": reg, "red": red, "logit": logit}


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def predict(model, loader, dev, amp):
    model.eval()
    regs, reds, probs, losses = [], [], [], []
    for b in loader:
        b = to_dev(b, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            o = model(b)
        regs.append(o["reg"].clamp(0, 1).cpu().numpy().astype(np.float16))
        reds.append(o["red"].clamp(0, 1).cpu().numpy().astype(np.float16))
        probs.append(torch.sigmoid(o["logit"]).cpu().numpy().astype(np.float16))
    return {"reg": np.concatenate(regs), "red": np.concatenate(reds), "prob": np.concatenate(probs)}


@torch.no_grad()
def val_loss(model, loader, dev, amp, a, max_batches=0):
    model.eval()
    tot, n = 0.0, 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        b = to_dev(b, dev)
        vr, vc, lab = model.fb.targets(b, a.thresh)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            o = model(b)
        l, _ = combined_loss(o, b, vr, vc, lab, model.H, a.bce_weight, a.red_weight, a.pos_weight)
        tot += float(l); n += 1
    return tot / max(n, 1)


def build_core(a, mi, in_dim, out_dim):
    ew = None
    if a.edge_weight == "dist" and mi.edge_dist is not None:
        d = mi.edge_dist; ew = np.exp(-(d / np.std(d)) ** 2)
    if a.model == "dcrnn":
        return DCRNN(mi.N, in_dim, a.horizons, mi.edge_index, ew, hidden=a.rnn_hidden, layers=a.rnn_layers)
    if a.model == "gwn":
        return GraphWaveNet(mi.N, in_dim, out_dim, a.adj, mi.edge_index, ew, a.hidden, a.hidden,
                            a.skip, a.end, dropout=a.dropout, apt_dim=a.apt_dim)
    return STGCN(mi.N, in_dim, out_dim, mi.edge_index, ew, hidden=max(a.hidden, 32), P=a.P)


# --------------------------------------------------------------------- train
def train_neural(a, mi, norm, fb, run_dir, log, dev):
    H = len(a.horizons)
    amp = dev.type == "cuda" and not a.no_amp
    core = build_core(a, mi, fb.in_dim + 4, 3 * H)
    model = Forecaster(fb, core, H, residual=not a.no_residual).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model {a.model}{' adj=' + a.adj if a.model == 'gwn' else ''} params={n_params:,} in_dim={fb.in_dim + 4} amp={amp}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    tr_anch = mi.anchors("train", a.P, a.horizons)
    va_anch = mi.anchors("val", a.P, a.horizons)
    if a.max_eval_anchors:
        va_anch = va_anch[:a.max_eval_anchors]
    log(f"anchors train={len(tr_anch)} val={len(va_anch)}")
    st = {"epoch": 0, "best_val": float("inf"), "bad": 0, "elapsed": 0.0, "history": []}
    last_p, best_p = os.path.join(run_dir, "ckpt_last.pt"), os.path.join(run_dir, "ckpt_best.pt")
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        log(f"RESUMED from epoch {st['epoch']} (best val {st['best_val']:.5f}, {st['elapsed'] / 60:.1f} min used)")
    va_loader = D.make_loader(mi, va_anch, a.P, a.horizons, a.eval_batch_size, None, a.num_workers)
    budget = a.time_budget_min * 60
    stop = False
    while not stop and st["epoch"] < a.max_epochs and st["bad"] < a.patience and st["elapsed"] < budget:
        ep = st["epoch"]
        seed_all(a.seed + ep)
        loader = D.make_loader(mi, tr_anch, a.P, a.horizons, a.batch_size, a.seed + ep, a.num_workers)
        model.train()
        t0 = time.time(); run = {"loss": 0.0, "mae": 0.0, "bce": 0.0}; nb = 0
        for i, b in enumerate(loader):
            if a.max_train_batches and i >= a.max_train_batches:
                break
            b = to_dev(b, dev)
            vr, vc, lab = fb.targets(b, a.thresh)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                o = model(b)
            loss, parts = combined_loss(o, b, vr, vc, lab, H, a.bce_weight, a.red_weight, a.pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt); scaler.update()
            run["loss"] += float(loss); run["mae"] += parts["mae"]; run["bce"] += parts["bce"]; nb += 1
            if i % 100 == 0:
                log(f"  ep{ep} it{i} loss {float(loss):.4f} mae {parts['mae']:.4f} bce {parts['bce']:.4f}"
                    f" ({time.time() - t0:.0f}s)")
            if st["elapsed"] + time.time() - t0 > budget:
                log("  time budget reached inside epoch"); stop = True
                break
        vl = val_loss(model, va_loader, dev, amp, a, a.max_val_batches)
        st["elapsed"] += time.time() - t0
        st["epoch"] = ep + 1
        rec = {k: v / max(nb, 1) for k, v in run.items()}
        rec.update(epoch=ep, val=vl, sec=time.time() - t0)
        st["history"].append(rec)
        if vl < st["best_val"]:
            st["best_val"], st["bad"] = vl, 0
            torch.save({"model": model.state_dict()}, best_p)
        else:
            st["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "state": st}, last_p + ".tmp")
        os.replace(last_p + ".tmp", last_p)
        log(f"epoch {ep}: train {rec['loss']:.4f} val {vl:.5f} best {st['best_val']:.5f} bad {st['bad']}"
            f" | {rec['sec']:.0f}s, total {st['elapsed'] / 60:.1f} min")
    log(f"training finished: epochs={st['epoch']} best_val={st['best_val']:.5f}")
    if os.path.exists(best_p):
        model.load_state_dict(torch.load(best_p, map_location=dev, weights_only=False)["model"])

    def pred_fn(anchors):
        ld = D.make_loader(mi, anchors, a.P, a.horizons, a.eval_batch_size, None, a.num_workers)
        return predict(model, ld, dev, amp)
    info = {"n_params": n_params, "epochs": st["epoch"], "best_val_loss": st["best_val"],
            "train_minutes": st["elapsed"] / 60, "history": st["history"]}
    return pred_fn, info, 0.5


# ---------------------------------------------------------------------- main
def main(argv=None):
    a = get_args(argv)
    run_dir = os.path.join(a.results_dir, a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "metrics.json")) and os.path.exists(os.path.join(run_dir, "test_preds.npz")) \
            and not a.force:
        print(f"{run_dir}/metrics.json exists; skipping (use --force to redo)")
        return
    log = Logger(os.path.join(run_dir, "log.txt"))
    with open(os.path.join(run_dir, "args.json"), "w") as fh:
        json.dump(vars(a), fh, indent=1)
    seed_all(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t_start = time.time()
    mi = D.ModelInput(a.data_dir, in_memory=a.in_memory)
    if a.train_frac < 1:
        s0, e0 = mi.split["train"]
        mi.split["train"] = (s0, s0 + max(int(round(a.train_frac * (e0 - s0))), a.P + max(a.horizons) + 1))
        log(f"train_frac={a.train_frac}: train steps {mi.split['train']} (chronological prefix)")
    if a.node_subset:
        idx = subset_nodes(mi, a.node_subset, a.seed)
        log(f"node subset: {len(idx)} nodes, {mi.edge_index.shape[1]} edges")
    hour, weekend, tsrc = mi.time_info()
    log(f"data T={mi.T} N={mi.N} F={mi.F} split={mi.split} time-of-day from {tsrc}; device={dev}")
    norm_p = os.path.join(run_dir, "norm.json")
    if os.path.exists(norm_p) and not a.node_subset:
        with open(norm_p) as fh:
            norm = D.Norm.from_json(json.load(fh))
    else:
        norm = D.compute_norm(mi, seed=a.seed)
        with open(norm_p, "w") as fh:
            json.dump(norm.to_json(), fh)
    fb = D.FeatureBuilder(mi, norm, drop_feats=POS_FEATS if a.no_pos_feats else (), use_weather=not a.no_weather)
    H = a.horizons
    te_anch = mi.anchors("test", a.P, H)
    va_anch = mi.anchors("val", a.P, H)
    if a.max_eval_anchors:
        te_anch, va_anch = te_anch[:a.max_eval_anchors], va_anch[:a.max_eval_anchors]
    info = {}
    if a.model == "persistence":
        def pred_fn(anch):
            return persistence_predict(fb, D.make_loader(mi, anch, a.P, H, 16, None, 0), len(H))
        default_cut = a.thresh
    elif a.model == "hist_avg":
        ha = HistAvg(mi, a.thresh)
        log(f"hist_avg table built from train; time bins from {ha.time_src}")
        pred_fn = lambda anch: ha.predict(anch, H)  # noqa: E731
        default_cut = 0.5
    else:
        pred_fn, info, default_cut = train_neural(a, mi, norm, fb.to(dev), run_dir, log, dev)
    # threshold tuned on VAL (max F1 per horizon); the default cut is also reported
    log(f"predicting val ({len(va_anch)}) and test ({len(te_anch)}) anchors")
    pv = pred_fn(va_anch)
    keep = mi.node_keep[None]
    tuned = []
    for hi, h in enumerate(H):
        y = gather_feature(mi.X, va_anch + h, mi.i_red) if len(va_anch) else np.zeros((0, mi.N), np.float32)
        v = np.asarray(mi.mask[va_anch + h]) & np.isfinite(y) & keep
        if a.model == "persistence" or not v.any():   # persistence's rule IS "red_share >= thresh": no tuning
            tuned.append(float(default_cut))
        else:
            tuned.append(best_f1_threshold(y[v] >= a.thresh, pv["prob"][:, hi][v]))
    del pv
    pt = pred_fn(te_anch)
    log(f"val-tuned cuts {tuned}")
    meta = {"run_name": a.run_name, "model": a.model, "adj": a.adj if a.model == "gwn" else "",
            "thresh": a.thresh, "seed": a.seed, "P": a.P, "train_frac": a.train_frac,
            "no_pos_feats": bool(a.no_pos_feats), "node_subset": a.node_subset, "data_dir": os.path.abspath(a.data_dir),
            "no_weather": bool(a.no_weather), "cuts": tuned, "default_cut": float(default_cut), "anchor_convention": "t_index = last input step",
            **info}
    if a.node_subset:
        meta["node_ids"] = mi.node_ids.tolist()
    save_preds(run_dir, te_anch, H, pt["reg"], pt["prob"], pt["red"], meta)
    evaluate_run(run_dir, mi=mi, segments=a.segments,
                 extra={"wall_minutes": (time.time() - t_start) / 60})
    log(f"done in {(time.time() - t_start) / 60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
