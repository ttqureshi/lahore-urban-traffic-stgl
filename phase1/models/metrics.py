"""Masked losses and metrics. Every function takes an explicit boolean validity
mask and only ever reads target values at True positions (boolean indexing)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------- losses
def masked_mae(pred, target, valid):
    if valid.sum() == 0:
        return pred.sum() * 0.0
    return (pred[valid] - target[valid]).abs().mean()


def masked_bce(logit, label, valid, pos_weight=None):
    if valid.sum() == 0:
        return logit.sum() * 0.0
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, device=logit.device, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logit[valid].float(), label[valid].float(), pos_weight=pw)


def combined_loss(out, b, vr, vc, lab, H, bce_weight=1.0, red_weight=1.0, pos_weight=None):
    """out: dict reg (B,H,N), red (B,H,N), logit (B,H,N)."""
    l_mae = masked_mae(out["reg"], b["y_cong"], vr)
    l_red = masked_mae(out["red"], b["y_red"], vc)
    l_bce = masked_bce(out["logit"], lab, vc, pos_weight)
    total = l_mae + red_weight * l_red + bce_weight * l_bce
    return total, {"mae": float(l_mae), "red_mae": float(l_red), "bce": float(l_bce)}


# ---------------------------------------------------------------------- metrics
def auroc_auprc(y, s):
    """Exact AUROC (trapezoid, ties grouped) and average precision (sklearn definition)."""
    y = np.asarray(y, bool); s = np.asarray(s, np.float32)
    n_pos = int(y.sum()); n = len(y)
    if n_pos == 0 or n_pos == n:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], n - 1]
    tps = np.cumsum(y, dtype=np.int64)[last]
    fps = (last + 1) - tps
    tpr = np.r_[0, tps / n_pos]; fpr = np.r_[0, fps / (n - n_pos)]
    auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    prec = tps / (tps + fps); rec = tps / n_pos
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    return auroc, ap


def prf(y_true, y_pred):
    tp = int(np.sum(y_true & y_pred)); fp = int(np.sum(~y_true & y_pred)); fn = int(np.sum(y_true & ~y_pred))
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and (p + r) > 0 else (0.0 if tp + fn else float("nan"))
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def best_f1_threshold(y, s):
    """Threshold on score maximising F1 (used on VAL only)."""
    y = np.asarray(y, bool); s = np.asarray(s, np.float32)
    if y.sum() == 0:
        return 0.5
    order = np.argsort(-s, kind="mergesort"); s2, y2 = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s2))[0], len(s2) - 1]
    tps = np.cumsum(y2)[last]; fps = (last + 1) - tps
    f1 = 2 * tps / (tps + fps + y.sum())
    return float(s2[last[int(np.argmax(f1))]])


def block_metrics(pred_reg, score, y_cong, y_red, vr, vc, now_red, now_v, thresh, cut):
    """All arrays (A,N) for one horizon. vr / vc / now_v are boolean validity masks.

    Returns regression, classification and transition metrics computed ONLY on valid cells.
    """
    out = {}
    pr, tc = pred_reg[vr].astype(np.float32), y_cong[vr].astype(np.float32)
    pr = np.clip(pr, 0, 1)
    out["n_reg"] = int(vr.sum())
    out["mae"] = float(np.abs(pr - tc).mean()) if len(pr) else float("nan")
    out["rmse"] = float(np.sqrt(((pr - tc) ** 2).mean())) if len(pr) else float("nan")
    yt = y_red[vc] >= thresh
    sc = score[vc].astype(np.float32)
    yp = sc >= cut
    out["n_cls"] = int(vc.sum()); out["pos_rate"] = float(yt.mean()) if len(yt) else float("nan")
    c = prf(yt, yp)
    out.update({k: c[k] for k in ("precision", "recall", "f1")})
    out["auroc"], out["auprc"] = auroc_auprc(yt, sc)
    # transitions: need both now and target valid
    vt = vc & now_v
    now = now_red[vt] >= thresh
    fut = y_red[vt] >= thresh
    pf = score[vt].astype(np.float32) >= cut
    sct = score[vt].astype(np.float32)
    tr = {}
    for name, base, true_ev, pred_ev in (
        ("emergence", ~now, ~now & fut, ~now & pf),
        ("persistence", now, now & fut, now & pf),
        ("dissipation", now, now & ~fut, now & ~pf),
    ):
        m = prf(true_ev, pred_ev)
        m["n_base"] = int(base.sum()); m["n_true"] = int(true_ev.sum()); m["n_pred"] = int(pred_ev.sum())
        # ranking quality within the base population (e.g. P(cong at t+h | not cong now))
        if name == "dissipation":
            m["auroc"], m["auprc"] = auroc_auprc(~fut[base], -sct[base])
        else:
            m["auroc"], m["auprc"] = auroc_auprc(fut[base], sct[base])
        tr[name] = m
    out["transitions"] = tr
    out["n_transition_cells"] = int(vt.sum())
    return out


def gather_feature(X, idx, f, chunk=128):
    """X[idx, :, f] as float32 (len(idx), N), reading the memmap in chunks."""
    idx = np.asarray(idx)
    out = np.empty((len(idx), X.shape[1]), np.float32)
    for i in range(0, len(idx), chunk):
        out[i:i + chunk] = np.asarray(X[idx[i:i + chunk]][:, :, f], np.float32)
    return out


def evaluate_split(mi, anchors, horizons, reg, score, thresh, cuts, road_type=None, peak_hours=((8, 10), (17, 20))):
    """reg/score: (A,H,N). cuts: list of decision thresholds per horizon. Returns nested dict."""
    hour, _, _ = mi.time_info()
    keep = mi.node_keep[None, :]
    now_red = gather_feature(mi.X, anchors, mi.i_red)
    now_v = np.asarray(mi.mask[anchors]) & np.isfinite(now_red) & keep
    res = {}
    for hi, h in enumerate(horizons):
        ti = anchors + h
        y_cong = gather_feature(mi.X, ti, mi.i_cong)
        y_red = gather_feature(mi.X, ti, mi.i_red)
        m = np.asarray(mi.mask[ti]) & keep
        vr = m & np.isfinite(y_cong)
        vc = m & np.isfinite(y_red)
        r = reg[:, hi].astype(np.float32); s = score[:, hi].astype(np.float32)
        args = lambda gr, gc, gn: block_metrics(r, s, y_cong, y_red, gr, gc, now_red, gn, thresh, cuts[hi])  # noqa: E731
        hres = {"overall": args(vr, vc, now_v), "cut": float(cuts[hi])}
        th = hour[ti]
        pk = np.zeros(len(ti), bool)
        for a, b in peak_hours:
            pk |= (th >= a) & (th < b)
        for name, sel in (("peak", pk), ("offpeak", ~pk)):
            g = sel[:, None]
            hres[f"time_{name}"] = args(vr & g, vc & g, now_v & g)
        if road_type is not None:
            for rt in np.unique(road_type):
                g = (road_type == rt)[None, :]
                hres[f"road_{rt}"] = args(vr & g, vc & g, now_v & g)
        res[f"h{h}"] = hres
    return res


def flatten_summary(metrics, horizons):
    row = {}
    for h in horizons:
        o = metrics[f"h{h}"]["overall"]
        for k in ("mae", "rmse", "f1", "precision", "recall", "auroc", "auprc"):
            row[f"{k}_h{h}"] = o[k]
        for t in ("emergence", "persistence", "dissipation"):
            row[f"{t}_f1_h{h}"] = o["transitions"][t]["f1"]
            row[f"{t}_auprc_h{h}"] = o["transitions"][t]["auprc"]
    return row
