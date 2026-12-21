"""Train + evaluate one FM-adapter variant on the cached Chronos-Bolt outputs.

  python -m models.fm_adapter.train_adapter --data_dir <model_input> --cache <cache_dir>/<tag> \
      --adapter gat --graph map --run_name fm_gat_map_s0

Flags for the ablations:
  --adapter {gat,mlp}          mlp = same budget, no message passing
  --graph {map,learned,both}   map = road graph (downstream + upstream relations); learned = kNN of
                               learnable node embeddings; both = all three relations
  --no_pos_feats               drop X features 7-11 (positions along the road) from NOW inputs
  --train_frac f               chronological prefix of the TRAIN split (little-data curve)
  --no_weather                 drop the weather inputs (the node's weather-cell values) from NOW inputs only
  --no_rep                     drop the encoder representation (FM quantiles only), "how much does
                               the embedding add"

Loss (valid target cells only: mask & finite & node_keep, from models.data.FeatureBuilder.targets):
  masked MAE(cong_score) + red_weight * masked MAE(red_share) + lam * masked focal-BCE(congested)
Outputs: <results_dir>/<run>/{preds_test.npz, metrics.json, log.txt, args.json, ckpt_*.pt}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .. import data as D
from ..metrics import masked_mae
from .common import Logger, load_mi, save_run, seed_all, to_dev
from .model import FMAdapter, count_params, focal_bce

POS_FEATS = [7, 8, 9, 10, 11]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--cache", required=True, help="cache folder written by fm_cache (…/<fm>_L96_k64)")
    p.add_argument("--results_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "results"))
    p.add_argument("--run_name", default=None)
    p.add_argument("--adapter", default="gat", choices=["gat", "mlp"])
    p.add_argument("--graph", default="map", choices=["map", "learned", "both"])
    p.add_argument("--no_pos_feats", action="store_true")
    p.add_argument("--no_rep", action="store_true")
    p.add_argument("--no_weather", action="store_true", help="drop weather inputs (NOW features) only")
    p.add_argument("--no_red_q", action="store_true", help="do not feed the red_share quantiles")
    p.add_argument("--train_frac", type=float, default=1.0)
    p.add_argument("--thresh", type=float, default=0.2)
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--edge_drop", type=float, default=0.1)
    p.add_argument("--knn", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=8, help="time steps per batch (full graph each)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--time_budget_min", type=float, default=90.0)
    p.add_argument("--lam", type=float, default=1.0, help="weight of focal BCE")
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--red_weight", type=float, default=0.5)
    p.add_argument("--cls_weight", default="sqrt", choices=["sqrt", "balanced", "none"])
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_train_batches", type=int, default=0)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--segments", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.run_name is None:
        a.run_name = f"fm_{a.adapter}_{a.graph}" + ("_nopos" if a.no_pos_feats else "") + \
            ("_norep" if a.no_rep else "") + ("_nowx" if a.no_weather else "") + (f"_tf{a.train_frac:g}" if a.train_frac < 1 else "") + \
            (f"_t{a.thresh:g}" if a.thresh != 0.2 else "") + f"_s{a.seed}"
    return a


# ---------------------------------------------------------------- cache + data
class FMCache:
    def __init__(self, path, node_ids=None):
        self.path = path
        with open(os.path.join(path, "meta.json")) as fh:
            self.meta = json.load(fh)
        pr = os.path.join(path, "progress.json")
        if os.path.exists(pr):
            with open(pr) as fh:
                if not json.load(fh).get("complete"):
                    raise RuntimeError(f"cache {path} is incomplete: re-run fm_cache to finish it")
        ld = lambda f: np.load(os.path.join(path, f), mmap_mode="r")  # noqa: E731
        self.steps, self.split = np.load(os.path.join(path, "steps.npy")), np.load(os.path.join(path, "split.npy"))
        self.rep, self.qc, self.qr, self.nobs = ld("rep.npy"), ld("qc.npy"), ld("qr.npy"), ld("nobs.npy")
        self.pos = {int(t): i for i, t in enumerate(self.steps)}
        self.L = self.meta["L"]

    def anchors(self, split):
        return self.steps[self.split == {"train": 0, "val": 1, "test": 2}[split]]


class CachedDataset(torch.utils.data.Dataset):
    """One item = one anchor step t: inputs at t (only <= t), cached FM outputs, targets at t+h."""

    def __init__(self, mi, cache, anchors, horizons):
        self.mi, self.c, self.anchors = mi, cache, np.asarray(anchors, np.int64)
        self.h = np.asarray(horizons, np.int64)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        mi, c, t = self.mi, self.c, int(self.anchors[i])
        s = c.pos[t]
        ti = t + self.h
        y = np.asarray(mi.X[ti][:, :, [mi.i_cong, mi.i_red]], dtype=np.float32)
        x_t = np.asarray(mi.X[t:t + 1], dtype=np.float16)
        return {
            "anchor": t,
            "x": torch.from_numpy(np.array(x_t)), "m": torch.from_numpy(np.asarray(mi.mask[t:t + 1], bool)),
            "tf": torch.from_numpy(np.asarray(mi.time_feats[t:t + 1], np.float32)),
            "w": torch.from_numpy(np.asarray(mi.weather[t:t + 1], np.float32)),
            "gap": torch.from_numpy(np.asarray(mi.gap_before_min[t:t + 1], np.float32)),
            "rep": torch.from_numpy(np.array(c.rep[s])), "qc": torch.from_numpy(np.array(c.qc[s])),
            "qr": torch.from_numpy(np.array(c.qr[s])), "nobs": torch.from_numpy(np.array(c.nobs[s])),
            "y_cong": torch.from_numpy(y[..., 0]), "y_red": torch.from_numpy(y[..., 1]),
            "y_mask": torch.from_numpy(np.asarray(mi.mask[ti], bool)),
            "now_red": torch.from_numpy(np.asarray(mi.X[t, :, mi.i_red], np.float32)),
            "now_mask": torch.from_numpy(np.asarray(mi.mask[t], bool)),
        }


def loader(ds, bs, seed=None, nw=0):
    order = np.arange(len(ds)) if seed is None else np.random.default_rng(seed).permutation(len(ds))
    return torch.utils.data.DataLoader(ds, batch_size=bs, sampler=order.tolist(), num_workers=nw,
                                       pin_memory=torch.cuda.is_available())


class Wrapper(nn.Module):
    """Builds adapter inputs from a raw batch (on device) and calls FMAdapter."""

    def __init__(self, mi, norm, cache, a):
        super().__init__()
        drop = POS_FEATS if a.no_pos_feats else ()
        try:
            self.fb = D.FeatureBuilder(mi, norm, drop_feats=drop)
            keep = list(range(self.fb.in_dim))
            F_used = self.fb.F
        except TypeError:          # older models.data without drop_feats: drop the columns ourselves
            self.fb = D.FeatureBuilder(mi, norm)
            dset = set(drop) | {mi.F + i for i in drop}
            keep = [i for i in range(self.fb.in_dim) if i not in dset]
            F_used = mi.F
        # FeatureBuilder.inputs layout: [x F | finite F | mask 1 | time n_tf | weather W | gap 1 | static S]
        w0 = 2 * F_used + 1 + self.fb.n_tf
        self.weather_cols = list(range(w0, w0 + self.fb.W))
        if a.no_weather:
            keep = [i for i in keep if i not in set(self.weather_cols)]
        self.register_buffer("keep_cols", torch.as_tensor(keep, dtype=torch.long))
        self.thresh, self.L, self.use_red_q = a.thresh, cache.L, not a.no_red_q
        H = len(a.horizons)
        n_fm = 9 + (9 if self.use_red_q else 0) + 2
        rep_dim = cache.rep.shape[-1]
        self.net = FMAdapter(mi.N, len(keep), rep_dim, n_fm, H, mi.edge_index, mi.edge_dist, a.adapter, a.graph,
                             a.hidden, 64, a.layers, a.heads, a.dropout, a.edge_drop, a.knn,
                             use_rep=not a.no_rep)

    def fm_inputs(self, b):
        qc, qr = b["qc"].float(), b["qr"].float()                   # (B,N,H,9)
        has = torch.isfinite(qc).all(-1).all(-1)                    # (B,N) FM had some context
        fc = self.fb.node_cong[None, :, None, None].expand_as(qc)
        fr = self.fb.node_red[None, :, None, None].expand_as(qr)
        qc = torch.where(torch.isfinite(qc), qc, fc); qr = torch.where(torch.isfinite(qr), qr, fr)
        sel = [0, 4, 8]
        parts = [qc[..., sel].flatten(-2)]
        if self.use_red_q:
            parts.append(qr[..., sel].flatten(-2))
        parts += [has.float()[..., None], (b["nobs"].float() / self.L)[..., None]]
        return torch.cat(parts, -1), qc[..., 4].permute(0, 2, 1), qr[..., 4].permute(0, 2, 1)

    def now_state(self, b):
        r = b["now_red"]
        v = b["now_mask"] & torch.isfinite(r) & self.fb.node_keep[None]
        cong = torch.nan_to_num(r) >= self.thresh
        return torch.where(v, cong.long(), torch.full_like(cong, 2, dtype=torch.long))

    def forward(self, b):
        x = self.fb.inputs(b)[:, -1]                                # (B,N,C) at step t only
        x = x.index_select(-1, self.keep_cols)
        fm, med_c, med_r = self.fm_inputs(b)
        rep = torch.nan_to_num(b["rep"].float())
        return self.net(x, rep, fm, med_c, med_r, self.now_state(b))


def class_weights(mi, anchors, horizons, thresh, kind, n=200, seed=0):
    if kind == "none":
        return 1.0, 1.0, float("nan")
    rng = np.random.default_rng(seed)
    t = rng.choice(anchors, size=min(n, len(anchors)), replace=False) + horizons[0]
    y = np.asarray(mi.X[np.sort(t)][:, :, mi.i_red], np.float32)
    v = np.asarray(mi.mask[np.sort(t)]) & np.isfinite(y) & mi.node_keep[None]
    p = float((y[v] >= thresh).mean()) if v.any() else 0.5
    p = min(max(p, 1e-4), 0.5)
    w = (1 - p) / p
    return (math.sqrt(w) if kind == "sqrt" else w), 1.0, p


def losses(out, b, fb, a, wpos, wneg):
    vr, vc, lab = fb.targets(b, a.thresh)
    l_mae = masked_mae(out["reg"].float(), b["y_cong"], vr)
    l_red = masked_mae(out["red"].float(), b["y_red"], vc)
    l_f = focal_bce(out["logit"], lab, vc, a.gamma, wpos, wneg)
    return l_mae + a.red_weight * l_red + a.lam * l_f, {"mae": float(l_mae), "red": float(l_red), "focal": float(l_f)}


@torch.no_grad()
def predict(model, ld, dev, amp):
    model.eval()
    regs, reds, probs = [], [], []
    for b in ld:
        b = to_dev(b, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            o = model(b)
        regs.append(o["reg"].float().clamp(0, 1).cpu().numpy().astype(np.float16))
        reds.append(o["red"].float().clamp(0, 1).cpu().numpy().astype(np.float16))
        probs.append(torch.sigmoid(o["logit"].float()).cpu().numpy().astype(np.float16))
    return {"reg": np.concatenate(regs), "red": np.concatenate(reds), "prob": np.concatenate(probs)}


@torch.no_grad()
def eval_loss(model, ld, dev, amp, a, wpos, wneg):
    model.eval()
    tot, n = 0.0, 0
    for b in ld:
        b = to_dev(b, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            o = model(b)
        l, _ = losses(o, b, model.fb, a, wpos, wneg)
        tot += float(l); n += 1
    return tot / max(n, 1)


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
    seed_all(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda" and not a.no_amp
    t_start = time.time()
    cache = FMCache(a.cache)
    sub = cache.meta.get("node_ids")
    mi = load_mi(a.data_dir, len(sub) if sub else 0, cache.meta.get("seed", 0), log)
    if sub is not None:
        assert np.array_equal(mi.node_ids, np.asarray(sub)), "node subset differs from the cache's"
    assert cache.rep.shape[1] == mi.N
    norm_p = os.path.join(run_dir, "norm.json")
    if os.path.exists(norm_p):
        with open(norm_p) as fh:
            norm = D.Norm.from_json(json.load(fh))
    else:
        norm = D.compute_norm(mi, seed=a.seed)
        with open(norm_p, "w") as fh:
            json.dump(norm.to_json(), fh)
    tr = cache.anchors("train"); va = cache.anchors("val"); te = cache.anchors("test")
    if a.train_frac < 1:
        s, e = mi.split["train"]
        tr = tr[tr < s + a.train_frac * (e - s)]
    log(f"data N={mi.N} | cached anchors train={len(tr)} (frac {a.train_frac}) val={len(va)} test={len(te)} "
        f"| FM {cache.meta['fm']} L={cache.L} rep_dim={cache.rep.shape[-1]} | device {dev} amp {amp}")
    model = Wrapper(mi, norm, cache, a).to(dev)
    n_params = count_params(model)
    log(f"adapter={a.adapter} graph={a.graph} relations={model.net.relations} trainable params={n_params:,} "
        f"(Chronos frozen, not counted) in_now={len(model.keep_cols)}")
    wpos, wneg, prate = class_weights(mi, tr, a.horizons, a.thresh, a.cls_weight, seed=a.seed)
    log(f"train positive rate {prate:.4f} -> focal class weights pos {wpos:.2f} neg {wneg:.2f}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = math.ceil(len(tr) / a.batch_size)
    if a.max_train_batches:
        steps_per_epoch = min(steps_per_epoch, a.max_train_batches)
    total = max(1, steps_per_epoch * a.max_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps_per_epoch // 2)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    st = {"epoch": 0, "best_val": float("inf"), "bad": 0, "elapsed": 0.0, "history": []}
    last_p, best_p = os.path.join(run_dir, "ckpt_last.pt"), os.path.join(run_dir, "ckpt_best.pt")
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); st = ck["state"]
        log(f"RESUMED from epoch {st['epoch']} (best val {st['best_val']:.5f})")
    va_ld = loader(CachedDataset(mi, cache, va, a.horizons), a.batch_size, None, a.num_workers)
    budget = a.time_budget_min * 60
    stop = False
    while not stop and st["epoch"] < a.max_epochs and st["bad"] < a.patience and st["elapsed"] < budget:
        ep = st["epoch"]
        seed_all(a.seed + ep)
        model.net.refresh_learned_graph()
        model.train()
        ld = loader(CachedDataset(mi, cache, tr, a.horizons), a.batch_size, a.seed + ep, a.num_workers)
        t0 = time.time(); run = {"loss": 0.0, "mae": 0.0, "focal": 0.0}; nb = 0
        for i, b in enumerate(ld):
            if a.max_train_batches and i >= a.max_train_batches:
                break
            b = to_dev(b, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                o = model(b)
            loss, parts = losses(o, b, model.fb, a, wpos, wneg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt); scaler.update(); sched.step()
            run["loss"] += float(loss); run["mae"] += parts["mae"]; run["focal"] += parts["focal"]; nb += 1
            if i % 100 == 0:
                log(f"  ep{ep} it{i}/{steps_per_epoch} loss {float(loss):.4f} mae {parts['mae']:.4f} "
                    f"focal {parts['focal']:.4f} ({time.time() - t0:.0f}s)")
            if st["elapsed"] + time.time() - t0 > budget:
                log("  time budget reached inside epoch"); stop = True
                break
        vl = eval_loss(model, va_ld, dev, amp, a, wpos, wneg)
        st["elapsed"] += time.time() - t0; st["epoch"] = ep + 1
        rec = {k: v / max(nb, 1) for k, v in run.items()}
        rec.update(epoch=ep, val=vl, sec=time.time() - t0); st["history"].append(rec)
        if vl < st["best_val"]:
            st["best_val"], st["bad"] = vl, 0
            torch.save({"model": model.state_dict()}, best_p)
        else:
            st["bad"] += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": st}, last_p + ".tmp")
        os.replace(last_p + ".tmp", last_p)
        log(f"epoch {ep}: train {rec['loss']:.4f} (mae {rec['mae']:.4f}) val {vl:.5f} best {st['best_val']:.5f} "
            f"bad {st['bad']} | {rec['sec']:.0f}s, total {st['elapsed'] / 60:.1f} min")
    log(f"training finished: epochs={st['epoch']} best_val={st['best_val']:.5f}")
    if os.path.exists(best_p):
        model.load_state_dict(torch.load(best_p, map_location=dev, weights_only=False)["model"])
    pv = predict(model, va_ld, dev, amp)
    pt = predict(model, loader(CachedDataset(mi, cache, te, a.horizons), a.batch_size, None, a.num_workers), dev, amp)
    info = {"n_params": n_params, "epochs": st["epoch"], "best_val_loss": st["best_val"],
            "train_minutes": st["elapsed"] / 60, "history": st["history"], "fm": cache.meta["fm"],
            "adapter": a.adapter, "graph": a.graph, "train_frac": a.train_frac, "no_pos_feats": a.no_pos_feats,
            "no_rep": a.no_rep, "no_weather": a.no_weather, "n_train_anchors": int(len(tr)), "train_pos_rate": prate}
    a.P_anchor = cache.meta.get("P_anchor", 12)
    a.node_subset = len(sub) if sub else 0
    res = save_run(a, mi, run_dir, a.results_dir, f"fm_{a.adapter}", a.graph, te, va, pt, pv, info, log)
    log(f"done in {(time.time() - t_start) / 60:.1f} min -> {run_dir}")
    return res


if __name__ == "__main__":
    main()
