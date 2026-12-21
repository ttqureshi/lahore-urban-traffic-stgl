"""Score ANY model from the shared prediction file results/<run_name>/test_preds.npz.

  python -m phase1.models.evaluate results/<run_name>               # from the project root
  python -m models.evaluate results/<run_name> --thresh 0.5         # from phase1/: re-score at 0.5

Shared prediction format (every model writes it, incl. fm_adapter):
  t_index    (K,)      int   test ANCHOR step = last input step ("now"); target step = t_index + h
  horizons   (3,)      int   [1, 2, 4]
  pred_score (K,N,3)   f16   predicted cong_score at t+h
  prob_cong  (K,N,3)   f16   P(red_share >= thresh at t+h)
  pred_red   (K,N,3)   f16   OPTIONAL predicted red_share (lets --thresh re-scoring use it)
  meta_json  str             json: run_name, model, thresh (training threshold), optional cuts
                             (decision cut on prob_cong per horizon, e.g. tuned on val; default 0.5),
                             data_dir, node_ids (if a node subset), and any extra info (adj, train_frac, ...)
Outputs: <run>/metrics.json (or metrics_t<thr>.json when re-scored at another threshold)
and one row appended to results/summary.csv (or results/summary_rethresh.csv).
All metrics use only target cells with mask True, finite target and node_keep True.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from . import data as D
from .metrics import evaluate_split, flatten_summary

PHASE1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(PHASE1, "output2", "model_input")
META_COLS = ("run_name", "model", "adj", "thresh", "seed", "train_frac", "no_pos_feats", "no_weather", "node_subset",
             "epochs", "train_minutes", "n_params")


def save_preds(run_dir, t_index, horizons, reg, prob, red=None, meta=None):
    """reg/prob/red given as (K,H,N) (internal layout) -> stored as (K,N,H) float16."""
    f = lambda a: np.ascontiguousarray(np.transpose(np.asarray(a), (0, 2, 1))).astype(np.float16)  # noqa: E731
    out = dict(t_index=np.asarray(t_index, np.int64), horizons=np.asarray(horizons, np.int64),
               pred_score=f(reg), prob_cong=f(prob), meta_json=json.dumps(meta or {}, default=float))
    if red is not None:
        out["pred_red"] = f(red)
    np.savez_compressed(os.path.join(run_dir, "test_preds.npz"), **out)


def append_summary(results_dir, res, H, name="summary.csv"):
    row = {k: res.get(k, "") for k in META_COLS}
    row.update(flatten_summary(res["test"], H))
    path = os.path.join(results_dir, name)
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as fh:
            header = next(csv.reader(fh), [])
        if header != list(row):          # schema changed: start a fresh file, keep the old one
            os.replace(path, path + ".old"); new = True
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def evaluate_run(run_dir, data_dir=None, thresh=None, segments=None, mi=None, extra=None, write=True):
    z = np.load(os.path.join(run_dir, "test_preds.npz"), allow_pickle=False)
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
    if extra:
        meta.update(extra)
    H = [int(h) for h in z["horizons"]]
    train_t = float(meta.get("thresh", 0.2))
    thr = train_t if thresh is None else float(thresh)
    if mi is None:
        dd = data_dir or (meta.get("data_dir") if meta.get("data_dir") and os.path.exists(meta["data_dir"]) else DEFAULT_DATA)
        mi = D.ModelInput(dd)
    rt = mi.road_type(segments)
    K, N, _ = z["pred_score"].shape
    if N != mi.N:                                   # predictions on a node subset
        ids = np.asarray(meta.get("node_ids", np.arange(N)))
        mi.X, mi.mask = np.asarray(mi.X[:, ids]), np.asarray(mi.mask[:, ids])
        mi.node_keep = mi.node_keep[ids]; mi.N = len(ids)
        rt = rt[ids] if rt is not None else None
    tr = lambda a: np.transpose(a, (0, 2, 1))  # noqa: E731   (K,N,H) -> (K,H,N)
    reg = tr(z["pred_score"])
    cuts_meta = meta.get("cuts") or [0.5] * len(H)
    if abs(thr - train_t) < 1e-9:
        score, cuts, kind = tr(z["prob_cong"]), list(cuts_meta), "prob_cong"
    elif "pred_red" in z:
        score, cuts, kind = tr(z["pred_red"]), [thr] * len(H), "pred_red"
    else:
        score, cuts, kind = tr(z["prob_cong"]), list(cuts_meta), f"prob_cong(trained at {train_t})"
    res = {k: meta.get(k, "") for k in META_COLS}
    res.update({k: v for k, v in meta.items() if k not in ("node_ids", "cuts")})
    res.update(thresh=thr, train_thresh=train_t, score_used=kind, cuts=cuts, horizons=H, n_test_anchors=int(K),
               time_src=mi.time_info()[2])
    res["test"] = evaluate_split(mi, z["t_index"], H, reg, score, thr, cuts, rt)
    dc = meta.get("default_cut")
    if kind == "prob_cong" and dc is not None and any(abs(c - dc) > 1e-9 for c in cuts):
        res["test_default_cut"] = evaluate_split(mi, z["t_index"], H, reg, score, thr, [dc] * len(H), rt)
    if write:
        same = abs(thr - train_t) < 1e-9
        out = os.path.join(run_dir, "metrics.json" if same else f"metrics_t{thr:g}.json")
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        append_summary(os.path.dirname(os.path.abspath(run_dir)), res, H,
                       "summary.csv" if same else "summary_rethresh.csv")
        for h in H:
            o = res["test"][f"h{h}"]["overall"]; t = o["transitions"]
            print(f"[{res.get('run_name')}] thr={thr:g} h={h}: MAE {o['mae']:.4f} RMSE {o['rmse']:.4f} "
                  f"F1 {o['f1']:.3f} AUROC {o['auroc']:.3f} AUPRC {o['auprc']:.3f} | emerg F1 {t['emergence']['f1']:.3f} "
                  f"AUPRC {t['emergence']['auprc']:.3f} | persist F1 {t['persistence']['f1']:.3f} "
                  f"| dissip F1 {t['dissipation']['f1']:.3f}", flush=True)
        print("wrote", out)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--thresh", type=float, default=None, help="re-score at this congestion threshold (e.g. 0.5)")
    p.add_argument("--segments", default=None)
    a = p.parse_args(argv)
    evaluate_run(a.run_dir, a.data_dir, a.thresh, a.segments)


if __name__ == "__main__":
    main()
