"""Build the final tables and figures from every results/<run>/metrics.json.

  python -m models.aggregate --results_dir results            (from phase1/)

Runs may come from different Colab / Kaggle sessions: copy all run folders into
one results/ first. Runs that differ only in seed are averaged (mean, and +-std
in the LaTeX tables when there are >= 2 seeds).

Writes to results/tables/ (CSV + LaTeX tabular snippets):
  summary_all.csv            one row per run (all horizons, all headline metrics)
  breakdown_all.csv          one row per run x horizon x group (overall, road_*, time_peak/offpeak)
  main.{csv,tex}             overall regression + classification per horizon (full data, all features, thr 0.2)
  transitions.{csv,tex}      emergence / persistence / dissipation F1 + AUPRC per horizon, with event counts
  road_type.{csv,tex}        per road type at --h_detail
  peak.{csv,tex}             peak (8-10, 17-20) vs off-peak at --h_detail
  little_data.{csv,tex}      metrics vs train_frac
  position_ablation.{csv,tex}  with vs without features 7-11
  weather_ablation.{csv,tex}   with vs without weather inputs
  rethresh_0.5.{csv,tex}     re-scored at red_share >= 0.5 (if metrics_t0.5.json exist)
and to results/figures/: learning_curve.png, transition_f1.png, error_map_<run>.png,
error_diff_map_<a>_vs_<b>.png (per-segment MAE difference, e.g. graph vs no graph).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from .evaluate import DEFAULT_DATA, PHASE1

H_DEFAULT = [1, 2, 4]
MIN_PER_STEP = 16
NICE = {"persistence": "Persistence", "hist_avg": "Historical avg.", "gwn_none": "GWN, no graph",
        "gwn_map": "GWN, road graph", "gwn_adaptive": "GWN, adaptive graph", "gwn_both": "GWN, road + adaptive",
        "dcrnn": "DCRNN", "stgcn": "STGCN"}
ORDER = ["persistence", "hist_avg", "gwn_none", "gwn_map", "gwn_adaptive", "gwn_both", "dcrnn", "stgcn"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"


def config_key(r):
    m = r.get("model", "")
    base = f"gwn_{r.get('adj')}" if m == "gwn" else m
    return base


def label(key):
    return NICE.get(key, key)


def load_runs(results_dir, pattern="metrics.json"):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*", pattern))):
        with open(f) as fh:
            r = json.load(fh)
        r["_dir"] = os.path.dirname(f)
        r.setdefault("run_name", os.path.basename(r["_dir"]))
        r["config"] = config_key(r)
        r["train_frac"] = float(r.get("train_frac") or 1.0)
        r["no_pos_feats"] = bool(r.get("no_pos_feats") or False)
        r["no_weather"] = bool(r.get("no_weather") or False)
        r["node_subset"] = int(r.get("node_subset") or 0)
        rows.append(r)
    return rows


def flat(r, group="overall"):
    out = {}
    for h in r.get("horizons", H_DEFAULT):
        g = r["test"][f"h{h}"].get(group)
        if g is None:
            continue
        for k in ("mae", "rmse", "f1", "precision", "recall", "auroc", "auprc", "pos_rate", "n_reg", "n_cls"):
            out[f"{k}_h{h}"] = g[k]
        for t, tm in g["transitions"].items():
            for k in ("f1", "precision", "recall", "auprc", "auroc", "n_true", "n_pred", "n_base"):
                out[f"{t}_{k}_h{h}"] = tm[k]
    return out


def frame(runs, group="overall"):
    recs = []
    for r in runs:
        d = {k: r.get(k) for k in ("run_name", "config", "model", "adj", "seed", "thresh", "train_frac",
                                   "no_pos_feats", "no_weather", "node_subset", "epochs", "train_minutes", "n_params")}
        d.update(flat(r, group))
        recs.append(d)
    return pd.DataFrame(recs)


def agg_seeds(df, keys):
    num = [c for c in df.columns if c not in keys and pd.api.types.is_numeric_dtype(df[c]) and c not in ("seed",)]
    g = df.groupby(keys, dropna=False)
    mean = g[num].mean().reset_index()
    std = g[num].std().reset_index()
    mean["n_seeds"] = g.size().values
    return mean, std


def sort_cfg(df):
    o = {k: i for i, k in enumerate(ORDER)}
    return df.assign(_o=df["config"].map(lambda c: o.get(c, 99))).sort_values(["_o", "config"]).drop(columns="_o")


def fmt(m, s=None, d=3):
    if m is None or (isinstance(m, float) and not np.isfinite(m)):
        return "--"
    t = f"{m:.{d}f}"
    if s is not None and np.isfinite(s):
        t += f"\\,$\\pm$\\,{s:.{d}f}"
    return t


def to_latex(mean, std, cols, header_groups, caption_cols, d=3, best=None):
    """cols: list of column names; header_groups: list of (title, ncols); caption_cols: sub-headers."""
    lines = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule"]
    if header_groups:
        lines.append(" & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{t}}}" for t, n in header_groups) + " \\\\")
        c0 = 2
        rules = []
        for _, n in header_groups:
            rules.append(f"\\cmidrule(lr){{{c0}-{c0 + n - 1}}}"); c0 += n
        lines.append(" ".join(rules))
    lines.append("Model & " + " & ".join(caption_cols) + " \\\\")
    lines.append("\\midrule")
    bests = {}
    for c in cols:
        if best and c in mean and mean[c].notna().any():
            lower = any(c.startswith(k) for k in ("mae", "rmse"))
            bests[c] = mean[c].min() if lower else mean[c].max()
    for i in range(len(mean)):
        row = mean.iloc[i]
        cells = []
        for c in cols:
            v = row.get(c, np.nan)
            sd = std.iloc[i].get(c, np.nan) if (std is not None and row.get("n_seeds", 1) > 1) else None
            t = fmt(v, sd, d)
            if best and c in bests and np.isfinite(v) and abs(v - bests[c]) < 1e-12:
                t = f"\\textbf{{{t}}}"
            cells.append(t)
        lines.append(f"{row['label']} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(df_mean, df_std, cols, name, out_dir, header_groups, sub, d=3, best=True):
    df_mean = df_mean.copy()
    if "label" not in df_mean:
        df_mean["label"] = df_mean["config"].map(label)
    keep = ["label"] + [c for c in df_mean.columns if c not in ("label",)]
    df_mean[keep].to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    with open(os.path.join(out_dir, f"{name}.tex"), "w") as fh:
        fh.write(to_latex(df_mean.reset_index(drop=True),
                          None if df_std is None else df_std.reset_index(drop=True), cols, header_groups, sub, d, best))


def hz_label(h):
    return f"$h{{=}}{h}$ ({h * MIN_PER_STEP} min)"


# ------------------------------------------------------------------- figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color="#eeeeee", lw=0.8); ax.set_axisbelow(True)


def fig_learning_curve(ld, h, path, plt):
    metrics = [("auprc", "AUPRC (congested)"), ("emergence_f1", "Emergence F1"), ("mae", "MAE (cong. score)")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    cfgs = [c for c in ORDER if c in set(ld["config"])] + sorted(set(ld["config"]) - set(ORDER))
    for ax, (m, title) in zip(axes, metrics):
        for i, c in enumerate(cfgs):
            s = ld[ld["config"] == c].sort_values("train_frac")
            col = f"{m}_h{h}"
            if col not in s or s[col].isna().all():
                continue
            ax.plot(s["train_frac"], s[col], "-o", color=SERIES[ORDER.index(c) % 8 if c in ORDER else i % 8],
                    lw=2, ms=6, mec="white", mew=1.5, label=label(c))
        ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.25, 1.0]); ax.set_xticklabels(["5%", "10%", "25%", "100%"])
        ax.set_title(title, fontsize=9, color=INK, loc="left"); ax.set_xlabel("share of training data", fontsize=8, color=INK2)
        _style(ax)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=min(len(l_), 5), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Little-data learning curve, horizon {h} step(s) (~{h * MIN_PER_STEP} min)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_transitions(main, h, path, plt):
    kinds = [("emergence", "Emergence"), ("persistence", "Persistence"), ("dissipation", "Dissipation")]
    labels = list(main["label"])
    x = np.arange(len(labels)); w = 0.26
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(labels) + 2), 3.2))
    for i, (k, t) in enumerate(kinds):
        v = main.get(f"{k}_f1_h{h}", pd.Series([np.nan] * len(main))).to_numpy(float)
        ax.bar(x + (i - 1) * w, np.nan_to_num(v), w - 0.03, color=SERIES[i], label=t, edgecolor="white", linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(f"F1, horizon {h} (~{h * MIN_PER_STEP} min)", fontsize=8, color=INK2)
    ax.set_ylim(0, 1); _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def per_segment_mae(run_dir, h, mi):
    z = np.load(os.path.join(run_dir, "test_preds.npz"))
    hs = [int(v) for v in z["horizons"]]
    hi = hs.index(h)
    t = z["t_index"] + h
    pred = z["pred_score"][:, :, hi].astype(np.float32)
    if pred.shape[1] != mi.N:
        return None
    err = np.zeros(mi.N); cnt = np.zeros(mi.N)
    for i in range(0, len(t), 128):
        y = np.asarray(mi.X[t[i:i + 128]][:, :, mi.i_cong], np.float32)
        v = np.asarray(mi.mask[t[i:i + 128]]) & np.isfinite(y) & mi.node_keep[None]
        e = np.where(v, np.abs(np.clip(pred[i:i + 128], 0, 1) - np.where(v, y, 0)), 0)
        err += e.sum(0); cnt += v.sum(0)
    out = np.full(mi.N, np.nan); ok = cnt >= 20
    out[ok] = err[ok] / cnt[ok]
    return out


def fig_map(values, segs, path, title, plt, diverging=False):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
    from shapely import wkt
    lines = [np.asarray(wkt.loads(g).coords) for g in segs["geometry_wkt"]]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    nan = ~np.isfinite(values)
    ax.add_collection(LineCollection([l for l, n in zip(lines, nan) if n], colors="#dddddd", linewidths=0.6))
    vals = values[~nan]
    if diverging:
        cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f6a57c", "#c4501b"])
        lim = np.nanpercentile(np.abs(vals), 98) or 1e-3
        norm = TwoSlopeNorm(0, -lim, lim)
    else:
        cmap = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
        norm = Normalize(np.nanpercentile(vals, 2), np.nanpercentile(vals, 98))
    lc = LineCollection([l for l, n in zip(lines, nan) if not n], array=vals, cmap=cmap, norm=norm, linewidths=1.3)
    ax.add_collection(lc)
    allc = np.concatenate(lines)
    ax.set_xlim(allc[:, 0].min(), allc[:, 0].max()); ax.set_ylim(allc[:, 1].min(), allc[:, 1].max())
    ax.set_aspect(1 / np.cos(np.deg2rad(allc[:, 1].mean())))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.01)
    cb.ax.tick_params(labelsize=7, colors=INK2); cb.outline.set_visible(False)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=220, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default=os.path.join(PHASE1, "results"))
    p.add_argument("--h_detail", type=int, default=2, help="horizon for road-type / peak / curve tables")
    p.add_argument("--data_dir", default=DEFAULT_DATA, help="for the per-segment error maps")
    p.add_argument("--segments", default=os.path.join(PHASE1, "output2", "graph", "segments.parquet"))
    p.add_argument("--map_runs", nargs="*", default=None, help="run names for error maps (default: best main run)")
    p.add_argument("--diff", nargs=2, default=None, metavar=("RUN_A", "RUN_B"),
                   help="per-segment MAE difference map A - B (default: gwn_both vs gwn_none if present)")
    p.add_argument("--include_subsets", action="store_true", help="also tabulate node-subset smoke runs")
    p.add_argument("--no_figures", action="store_true")
    a = p.parse_args(argv)
    R = a.results_dir
    tdir, fdir = os.path.join(R, "tables"), os.path.join(R, "figures")
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    runs = load_runs(R)
    if not a.include_subsets:
        runs = [r for r in runs if not r["node_subset"]]
    if not runs:
        print("no metrics.json found under", R); return
    h = a.h_detail
    H = runs[0].get("horizons", H_DEFAULT)
    full = frame(runs)
    full.to_csv(os.path.join(tdir, "summary_all.csv"), index=False)
    br = []
    for r in runs:
        for hh in r.get("horizons", H_DEFAULT):
            for grp, m in r["test"][f"h{hh}"].items():
                if isinstance(m, dict) and "mae" in m:
                    d = {"run_name": r["run_name"], "config": r["config"], "train_frac": r["train_frac"],
                         "no_pos_feats": r["no_pos_feats"], "no_weather": r["no_weather"], "seed": r.get("seed"), "horizon": hh, "group": grp}
                    d.update({k: m[k] for k in ("n_reg", "mae", "rmse", "n_cls", "pos_rate", "f1", "precision", "recall", "auroc", "auprc")})
                    for t, tm in m["transitions"].items():
                        d.update({f"{t}_{k}": tm[k] for k in ("n_base", "n_true", "precision", "recall", "f1", "auprc")})
                    br.append(d)
    pd.DataFrame(br).to_csv(os.path.join(tdir, "breakdown_all.csv"), index=False)
    keys = ["config", "train_frac", "no_pos_feats", "no_weather", "thresh"]
    nowx = lambda df: df["no_weather"].astype(bool)  # noqa: E731

    def main_sel(df):
        return df[(df["train_frac"] == 1.0) & (~df["no_pos_feats"].astype(bool)) & (~nowx(df))
                  & (np.isclose(df["thresh"].astype(float), 0.2))]

    # main table
    mean, std = agg_seeds(main_sel(full), keys); mean, std = sort_cfg(mean), std.loc[sort_cfg(mean).index] if len(std) else std
    cols = [f"{m}_h{hh}" for hh in H for m in ("mae", "rmse", "f1", "auroc", "auprc")]
    write(mean, std, cols, "main", tdir, [(hz_label(hh), 5) for hh in H], ["MAE", "RMSE", "F1", "AUROC", "AUPRC"] * len(H))
    main_mean = mean.assign(label=mean["config"].map(label))
    # transitions
    cols = [f"{t}_{m}_h{hh}" for hh in H for t, m in (("emergence", "f1"), ("emergence", "auprc"),
                                                    ("persistence", "f1"), ("dissipation", "f1"))]
    write(mean, std, cols, "transitions", tdir, [(hz_label(hh), 4) for hh in H],
          ["Em.\\ F1", "Em.\\ AUPRC", "Pers.\\ F1", "Diss.\\ F1"] * len(H))
    counts = mean[["config"] + [f"{t}_n_true_h{hh}" for hh in H for t in ("emergence", "persistence", "dissipation")
                                if f"{t}_n_true_h{hh}" in mean]].head(1)
    counts.to_csv(os.path.join(tdir, "transition_counts.csv"), index=False)
    # road type and peak at h_detail
    for name, groups in (("road_type", None), ("peak", ["time_peak", "time_offpeak"])):
        recs = []
        gs = groups or sorted({g for r in runs for g in r["test"][f"h{h}"] if g.startswith("road_")})
        for g in gs:
            fg = frame(runs, g); fg = main_sel(fg)
            if not len(fg):
                continue
            mg, _ = agg_seeds(fg, keys)
            mg["group"] = g.replace("road_", "").replace("time_", "")
            recs.append(mg)
        if not recs:
            continue
        long = pd.concat(recs)
        cols_keep = ["config", "group", f"mae_h{h}", f"f1_h{h}", f"auprc_h{h}", f"emergence_f1_h{h}",
                     f"emergence_auprc_h{h}", f"dissipation_f1_h{h}", f"pos_rate_h{h}", f"n_cls_h{h}"]
        long = long[[c for c in cols_keep if c in long]]
        long.assign(label=long["config"].map(label)).to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
        gnames = list(dict.fromkeys(long["group"]))
        for metric, mname in ((f"auprc_h{h}", "AUPRC"), (f"mae_h{h}", "MAE"), (f"emergence_f1_h{h}", "EmF1")):
            wide = long.pivot_table(index="config", columns="group", values=metric).reindex(columns=gnames).reset_index()
            wide = sort_cfg(wide)
            wide.columns = [str(c) for c in wide.columns]
            write(wide, None, gnames, f"{name}_{mname}", tdir, None, [g.replace("_", " ") for g in gnames])
    # little-data curve
    ld = full[(~full["no_pos_feats"].astype(bool)) & (~nowx(full)) & np.isclose(full["thresh"].astype(float), 0.2)]
    ld_mean, ld_std = agg_seeds(ld, keys)
    ld_mean = sort_cfg(ld_mean)
    multi = ld_mean.groupby("config")["train_frac"].nunique()
    ld_mean = ld_mean[ld_mean["config"].isin(multi[multi > 1].index)]
    if len(ld_mean):
        ld_mean["label"] = ld_mean["config"].map(label) + " (" + (ld_mean["train_frac"] * 100).round().astype(int).astype(str) + "\\%)"
        write(ld_mean, None, [f"mae_h{h}", f"f1_h{h}", f"auprc_h{h}", f"emergence_f1_h{h}", f"emergence_auprc_h{h}"],
              "little_data", tdir, None, ["MAE", "F1", "AUPRC", "Em.\\ F1", "Em.\\ AUPRC"], best=False)
    # position ablation
    pa = full[(full["train_frac"] == 1.0) & (~nowx(full)) & np.isclose(full["thresh"].astype(float), 0.2)]
    pm, _ = agg_seeds(pa, keys)
    both = pm.groupby("config")["no_pos_feats"].nunique()
    pm = sort_cfg(pm[pm["config"].isin(both[both > 1].index)])
    if len(pm):
        pm["label"] = pm["config"].map(label) + np.where(pm["no_pos_feats"].astype(bool), " w/o pos.\\ feats", "")
        write(pm, None, [f"mae_h{h}", f"f1_h{h}", f"auprc_h{h}", f"emergence_f1_h{h}", f"dissipation_f1_h{h}"],
              "position_ablation", tdir, None, ["MAE", "F1", "AUPRC", "Em.\\ F1", "Diss.\\ F1"], best=False)
    # weather ablation
    wa = full[(full["train_frac"] == 1.0) & (~full["no_pos_feats"].astype(bool)) & np.isclose(full["thresh"].astype(float), 0.2)]
    wm, _ = agg_seeds(wa, keys)
    bw = wm.groupby("config")["no_weather"].nunique()
    wm = sort_cfg(wm[wm["config"].isin(bw[bw > 1].index)])
    if len(wm):
        wm["label"] = wm["config"].map(label) + np.where(wm["no_weather"].astype(bool), " w/o weather", "")
        write(wm, None, [f"mae_h{h}", f"f1_h{h}", f"auprc_h{h}", f"emergence_f1_h{h}", f"dissipation_f1_h{h}"],
              "weather_ablation", tdir, None, ["MAE", "F1", "AUPRC", "Em.\\ F1", "Diss.\\ F1"], best=False)
    # re-threshold at 0.5
    rr = [r for r in load_runs(R, "metrics_t0.5.json") if a.include_subsets or not r["node_subset"]]
    if rr:
        f5 = frame(rr); f5["thresh"] = 0.5
        f5 = f5[(f5["train_frac"] == 1.0) & (~f5["no_pos_feats"].astype(bool)) & (~nowx(f5))]
        m5, s5 = agg_seeds(f5, keys); m5 = sort_cfg(m5)
        cols = [f"{m}_h{hh}" for hh in H for m in ("f1", "auprc", "emergence_f1")]
        write(m5, None, cols, "rethresh_0.5", tdir, [(hz_label(hh), 3) for hh in H], ["F1", "AUPRC", "Em.\\ F1"] * len(H))
    print("tables ->", tdir, sorted(os.listdir(tdir)))
    if a.no_figures:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2})
    if len(ld_mean):
        fig_learning_curve(ld_mean, h, os.path.join(fdir, "learning_curve.png"), plt)
    if len(main_mean):
        fig_transitions(main_mean, h, os.path.join(fdir, "transition_f1.png"), plt)
    # maps
    if os.path.exists(a.segments) and (os.path.exists(os.path.join(a.data_dir, "X.npy")) or os.path.exists(os.path.join(a.data_dir, "X_part_000.npy"))):
        from . import data as D
        mi = D.ModelInput(a.data_dir)
        segs = pd.read_parquet(a.segments, columns=["seg_id", "geometry_wkt"]).set_index("seg_id").loc[np.arange(mi.N)]
        by_name = {r["run_name"]: r for r in runs}
        names = a.map_runs
        if names is None:
            mm = main_sel(full).dropna(subset=[f"mae_h{h}"])
            names = [mm.sort_values(f"mae_h{h}").iloc[0]["run_name"]] if len(mm) else []
        for n in names:
            if n in by_name and os.path.exists(os.path.join(by_name[n]["_dir"], "test_preds.npz")):
                e = per_segment_mae(by_name[n]["_dir"], h, mi)
                if e is not None:
                    fig_map(e, segs, os.path.join(fdir, f"error_map_{n}.png"),
                            f"{label(by_name[n]['config'])}: per-segment MAE of congestion score, "
                            f"horizon {h} (~{h * MIN_PER_STEP} min). Grey = too few test cells", plt)
        diff = a.diff
        if diff is None:
            cand = {r["config"]: r["run_name"] for r in sorted(runs, key=lambda r: str(r.get("seed")), reverse=True)
                    if r["train_frac"] == 1.0 and not r["no_pos_feats"] and not r["no_weather"] and np.isclose(float(r["thresh"]), 0.2)}
            if "gwn_both" in cand and "gwn_none" in cand:
                diff = [cand["gwn_both"], cand["gwn_none"]]
        if diff and all(d in by_name for d in diff):
            ea = per_segment_mae(by_name[diff[0]]["_dir"], h, mi); eb = per_segment_mae(by_name[diff[1]]["_dir"], h, mi)
            if ea is not None and eb is not None:
                fig_map(ea - eb, segs, os.path.join(fdir, f"error_diff_map_{diff[0]}_vs_{diff[1]}.png"),
                        f"MAE difference {label(by_name[diff[0]]['config'])} minus {label(by_name[diff[1]]['config'])}, "
                        f"h={h}. Blue = graph model better", plt, diverging=True)
    else:
        print("maps skipped: need", a.segments, "and", a.data_dir)
    print("figures ->", fdir, sorted(os.listdir(fdir)))


if __name__ == "__main__":
    main()
