"""Build the final tables and figures from every results/<run>/metrics.json.

  python -m models.aggregate --results_dir results            (from phase1/)

Runs may come from different Colab / Kaggle sessions: copy all run folders into
one results/ first. Runs that differ only in seed are averaged (mean, and +-std
in the LaTeX tables when there are >= 2 seeds).

Writes to results/tables/ (CSV + LaTeX tabular snippets):
  summary_all.csv            one row per run (all horizons, all headline metrics)
  breakdown_all.csv          one row per run x horizon x group (overall, road_*, time_peak/offpeak)
  main.{csv,tex}             overall regression + classification per horizon (full data, all features, thr 0.2)
  main_compact.{csv,tex}     MAE / F1 / AUPRC per horizon (paper-width version of main)
  chronos_graph.{csv,tex}    Chronos adapters: MLP vs GAT (road / learned / both) vs no-embedding ablation
  cost.csv                   parameters, epochs, training minutes per model
  transitions.{csv,tex}      emergence / persistence / dissipation F1 + AUPRC per horizon, with event counts
  road_type.{csv,tex}        per road type at --h_detail
  peak.{csv,tex}             peak (8-10, 17-20) vs off-peak at --h_detail
  little_data.{csv,tex}      metrics vs train_frac
  little_data_auprc.{csv,tex} AUPRC per model x train_frac at the first and last horizon
  position_ablation.{csv,tex}  with vs without features 7-11
  weather_ablation.{csv,tex}   with vs without weather inputs
  rethresh_0.5.{csv,tex}     re-scored at red_share >= 0.5 (if metrics_t0.5.json exist)
and to results/figures/ (PDF + PNG): learning_curve, auprc_vs_horizon, transition_f1, error_map_<run>.png,
error_diff_map_<a>_vs_<b>.png (per-segment MAE difference, e.g. graph vs no graph).
If tables/per_segment_mae.csv exists (run,h,node,mae,n; made on Kaggle where the large test_preds.npz
live), error_diff_map_<a>_vs_<b>_h<h>.{pdf,png} and error_diff_stats_h<h>.csv are drawn from it instead.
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
        "dcrnn": "DCRNN", "stgcn": "STGCN",
        "zs_chronos-bolt-small": "Chronos-Bolt zero-shot", "zs_chronos2_univariate": "Chronos-2 zero-shot",
        "zs_chronos2_group": "Chronos-2 zero-shot, grouped",
        "fm_mlp": "Chronos + MLP (no graph)", "fm_gat_map": "Chronos + GAT, road graph",
        "fm_gat_learned": "Chronos + GAT, learned graph", "fm_gat_both": "Chronos + GAT, road + learned",
        "fm_gat_map_norep": "Chronos + GAT, road, no embedding"}
ORDER = ["persistence", "hist_avg", "gwn_none", "gwn_map", "gwn_adaptive", "gwn_both", "dcrnn", "stgcn",
         "zs_chronos-bolt-small", "zs_chronos2_univariate", "zs_chronos2_group",
         "fm_mlp", "fm_gat_map", "fm_gat_learned", "fm_gat_both", "fm_gat_map_norep"]
MAIN_EXCLUDE = {"fm_gat_map_norep"}          # ablation only, shown in the chronos_graph table
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# fixed colour + marker per model (colour follows the model in every figure); baselines in grey
STYLE = {"persistence": ("#999999", "x", "--"), "hist_avg": ("#999999", "s", ":"),
         "gwn_none": (SERIES[6], "v", "-"), "gwn_map": (SERIES[0], "o", "-"), "gwn_both": (SERIES[7], "^", "-"),
         "dcrnn": (SERIES[1], "D", "-"), "stgcn": (SERIES[2], "P", "-"),
         "zs_chronos-bolt-small": (SERIES[3], "*", "--"), "fm_mlp": (SERIES[4], "s", "-"),
         "fm_gat_map": (SERIES[5], "o", "-")}
INK, INK2 = "#191919", "#666666"


def config_key(r):
    m = r.get("model", "")
    if m == "gwn":
        return f"gwn_{r.get('adj')}"
    if m == "fm_gat":                                  # graph = map / learned / both
        return f"fm_gat_{r.get('adj')}" + ("_norep" if r.get("no_rep") else "")
    if m == "fm_mlp":
        return "fm_mlp" + ("_norep" if r.get("no_rep") else "")
    return m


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
    df = pd.DataFrame(recs)
    for c in ("epochs", "train_minutes", "n_params"):      # baselines store "" here
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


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
            lower = best == "min" or any(c.startswith(k) for k in ("mae", "rmse"))
            bests[c] = mean[c].min() if lower else mean[c].max()
    for i in range(len(mean)):
        row = mean.iloc[i]
        cells = []
        for c in cols:
            v = row.get(c, np.nan)
            sd = std.iloc[i].get(c, np.nan) if (std is not None and row.get("n_seeds", 1) > 1) else None
            t = fmt(v, sd, 4 if c.startswith(("mae", "rmse")) else d)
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
                          None if df_std is None else df_std.reset_index(drop=True), cols, header_groups, sub, d,
                          "min" if "MAE" in name else best))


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


def _save(fig, path_noext):
    fig.savefig(path_noext + ".pdf", bbox_inches="tight")
    fig.savefig(path_noext + ".png", dpi=300, bbox_inches="tight")


def _line(ax, x, y, c):
    col, mk, ls = STYLE.get(c, ("#444444", "o", "-"))
    ax.plot(x, y, ls=ls, marker=mk, color=col, lw=1.6, ms=5, mec="white", mew=0.8, label=label(c))


def fig_learning_curve(ld, hs, path, plt):
    """AUPRC vs share of training data, one panel per horizon (sized for a 3.5 in column)."""
    cfgs = [c for c in ORDER if c in set(ld["config"])]
    fig, axes = plt.subplots(1, len(hs), figsize=(3.5, 2.5), sharey=True)
    for ax, h in zip(np.atleast_1d(axes), hs):
        for c in cfgs:
            s = ld[ld["config"] == c].sort_values("train_frac")
            _line(ax, s["train_frac"], s[f"auprc_h{h}"], c)
        ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.25, 1.0]); ax.set_xticklabels(["5%", "10%", "25%", "100%"])
        ax.minorticks_off()
        ax.set_title(f"{h * MIN_PER_STEP} min ahead", fontsize=8, color=INK, loc="left")
        ax.set_xlabel("training data used", fontsize=7, color=INK2)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("AUPRC (congested)", fontsize=7, color=INK2)
    h_, l_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(w_pad=0.6); _save(fig, path); plt.close(fig)


def fig_horizon(main, cfgs, H, path, plt):
    """AUPRC vs forecast horizon for the main models."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = [h * MIN_PER_STEP for h in H]
    for c in [c for c in cfgs if c in set(main["config"])]:
        r = main[main["config"] == c].iloc[0]
        _line(ax, x, [r[f"auprc_h{h}"] for h in H], c)
    ax.set_xticks(x); ax.set_xticklabels([f"{v} min" for v in x])
    ax.set_xlabel("forecast horizon", fontsize=7, color=INK2); ax.set_ylabel("AUPRC (congested)", fontsize=7, color=INK2)
    _style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.5, handlelength=2.2)
    fig.tight_layout(); _save(fig, path); plt.close(fig)


def fig_transitions(main, cfgs, hs, path, plt):
    """Horizontal grouped bars: emergence / persistence / dissipation F1 per model, one panel per horizon."""
    kinds = [("emergence", "Emergence"), ("persistence", "Persistence"), ("dissipation", "Dissipation")]
    sub = main.set_index("config").loc[[c for c in cfgs if c in set(main["config"])]]
    y = np.arange(len(sub))[::-1]; w = 0.27
    fig, axes = plt.subplots(1, len(hs), figsize=(3.5, 0.32 * len(sub) + 0.9), sharey=True)
    for ax, h in zip(np.atleast_1d(axes), hs):
        for i, (k, t) in enumerate(kinds):
            v = sub[f"{k}_f1_h{h}"].to_numpy(float)
            ax.barh(y + (1 - i) * w, np.nan_to_num(v), w - 0.04, color=SERIES[i], label=t, edgecolor="white", linewidth=0.5)
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); _style(ax)
        ax.xaxis.grid(True, color="#eeeeee", lw=0.8); ax.yaxis.grid(False)
        ax.set_title(f"{h * MIN_PER_STEP} min ahead", fontsize=8, color=INK, loc="left")
        ax.set_xlabel("F1", fontsize=7, color=INK2)
    ax0 = np.atleast_1d(axes)[0]
    names = {"persistence": "Last value (persistence)"}       # avoid clash with the transition type
    ax0.set_yticks(y); ax0.set_yticklabels([names.get(c, label(c)) for c in sub.index], fontsize=6.5)
    h_, l_ = ax0.get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.6, 0.0))
    fig.tight_layout(w_pad=0.5); _save(fig, path); plt.close(fig)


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


def fig_map(values, segs, path, title, plt, diverging=False, size=6.5, cbar_label=None):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
    from shapely import wkt
    lines = [np.asarray(wkt.loads(g).coords) for g in segs["geometry_wkt"]]
    fig, ax = plt.subplots(figsize=(size, size))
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
    lc = LineCollection([l for l, n in zip(lines, nan) if not n], array=vals, cmap=cmap, norm=norm,
                        linewidths=1.3 * size / 6.5 + 0.3)
    ax.add_collection(lc)
    allc = np.concatenate(lines)
    ax.set_xlim(allc[:, 0].min(), allc[:, 0].max()); ax.set_ylim(allc[:, 1].min(), allc[:, 1].max())
    ax.set_aspect(1 / np.cos(np.deg2rad(allc[:, 1].mean())))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.01)
    cb.ax.tick_params(labelsize=6, colors=INK2); cb.outline.set_visible(False)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=6.5, color=INK2)
    ax.set_title(title, fontsize=7 if size < 5 else 9, color=INK, loc="left")
    fig.tight_layout()
    if path.endswith(".png"):
        fig.savefig(path, dpi=220, bbox_inches="tight")
    else:
        _save(fig, path)
    plt.close(fig)


def diff_maps_from_csv(csv_path, segs, pairs, h, fdir, tdir, plt):
    """Per-segment MAE difference A - B from a precomputed per_segment_mae.csv (run,h,node,mae,n).
    Used when the large test_preds.npz files live on Kaggle (computed there by a small CPU kernel)."""
    ps = pd.read_csv(csv_path)
    ps = ps[(ps["h"] == h) & (ps["n"] >= 20)]
    stats = []
    for ra, rb, title in pairs:
        A = ps[ps["run"] == ra].set_index("node")["mae"]; B = ps[ps["run"] == rb].set_index("node")["mae"]
        if A.empty or B.empty:
            continue
        d = (A - B).reindex(segs.index)
        v = d.to_numpy(float)
        fig_map(v, segs, os.path.join(fdir, f"error_diff_map_{ra}_vs_{rb}_h{h}"), title, plt, diverging=True,
                size=3.5, cbar_label="MAE difference (blue = first model better)")
        ok = np.isfinite(v)
        stats.append({"run_a": ra, "run_b": rb, "h": h, "n_segments": int(ok.sum()),
                      "share_a_better": float((v[ok] < 0).mean()), "mean_diff": float(v[ok].mean()),
                      "median_diff": float(np.median(v[ok])), "p05": float(np.percentile(v[ok], 5)),
                      "p95": float(np.percentile(v[ok], 95))})
    if stats:
        pd.DataFrame(stats).to_csv(os.path.join(tdir, f"error_diff_stats_h{h}.csv"), index=False)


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

    def full_sel(df):
        return df[(df["train_frac"] == 1.0) & (~df["no_pos_feats"].astype(bool)) & (~nowx(df))
                  & (np.isclose(df["thresh"].astype(float), 0.2))]

    def main_sel(df):
        df = full_sel(df)
        return df[~df["config"].isin(MAIN_EXCLUDE)]

    # main table
    mean, std = agg_seeds(main_sel(full), keys); mean, std = sort_cfg(mean), std.loc[sort_cfg(mean).index] if len(std) else std
    cols = [f"{m}_h{hh}" for hh in H for m in ("mae", "rmse", "f1", "auroc", "auprc")]
    write(mean, std, cols, "main", tdir, [(hz_label(hh), 5) for hh in H], ["MAE", "RMSE", "F1", "AUROC", "AUPRC"] * len(H))
    main_mean = mean.assign(label=mean["config"].map(label))
    # compact main table for the paper: MAE / F1 / AUPRC per horizon
    write(mean, std, [f"{m}_h{hh}" for hh in H for m in ("mae", "f1", "auprc")], "main_compact", tdir,
          [(hz_label(hh), 3) for hh in H], ["MAE", "F1", "AUPRC"] * len(H))
    # cost: parameters, epochs, training minutes (mean over seeds)
    cost = mean[["config", "n_seeds", "n_params", "epochs", "train_minutes"]].copy()
    cost.assign(label=cost["config"].map(label)).to_csv(os.path.join(tdir, "cost.csv"), index=False)
    # does Chronos need a graph? adapter variants (all full data, all features)
    cg, cgs = agg_seeds(full_sel(full)[lambda d: d["config"].str.startswith("fm_")], keys)
    if len(cg):
        cgs = cgs.loc[sort_cfg(cg).index]; cg = sort_cfg(cg)
        write(cg, cgs, [f"{m}_h{hh}" for hh in H for m in ("mae", "auprc", "emergence_f1")], "chronos_graph", tdir,
              [(hz_label(hh), 3) for hh in H], ["MAE", "AUPRC", "Em.\\ F1"] * len(H))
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
            write(wide, None, gnames, f"{name}_{mname}", tdir, None, [g.replace("_", " ") for g in gnames],
                  d=4 if mname == "MAE" else 3)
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
        fr = sorted(ld_mean["train_frac"].unique())
        hh2 = [H[0], H[-1]]
        wide = ld_mean.pivot_table(index="config", columns="train_frac", values=[f"auprc_h{x}" for x in hh2])
        wide.columns = [f"{m}_tf{f:g}" for m, f in wide.columns]
        wide = sort_cfg(wide.reset_index())
        cols = [f"auprc_h{x}_tf{f:g}" for x in hh2 for f in fr]
        write(wide, None, cols, "little_data_auprc", tdir, [(hz_label(x), len(fr)) for x in hh2],
              [f"{round(f * 100)}\\%" for f in fr] * 2)
    # position ablation
    pa = full[(full["train_frac"] == 1.0) & (~nowx(full)) & np.isclose(full["thresh"].astype(float), 0.2)]
    pm, _ = agg_seeds(pa, keys)
    both = pm.groupby("config")["no_pos_feats"].nunique()
    pm = sort_cfg(pm[pm["config"].isin(both[both > 1].index)])
    if len(pm):
        pm["label"] = pm["config"].map(label) + np.where(pm["no_pos_feats"].astype(bool), " w/o pos.\\ feats", "")
        write(pm, None, [f"mae_h{h}", f"f1_h{h}"] + [f"auprc_h{x}" for x in H] + [f"emergence_f1_h{h}", f"dissipation_f1_h{h}"],
              "position_ablation", tdir, None, ["MAE", "F1"] + [f"AUPRC h{x}" for x in H] + ["Em.\\ F1", "Diss.\\ F1"], best=False)
    # weather ablation
    wa = full[(full["train_frac"] == 1.0) & (~full["no_pos_feats"].astype(bool)) & np.isclose(full["thresh"].astype(float), 0.2)]
    wm, _ = agg_seeds(wa, keys)
    bw = wm.groupby("config")["no_weather"].nunique()
    wm = sort_cfg(wm[wm["config"].isin(bw[bw > 1].index)])
    if len(wm):
        wm["label"] = wm["config"].map(label) + np.where(wm["no_weather"].astype(bool), " w/o weather", "")
        write(wm, None, [f"mae_h{h}", f"f1_h{h}"] + [f"auprc_h{x}" for x in H] + [f"emergence_f1_h{h}", f"dissipation_f1_h{h}"],
              "weather_ablation", tdir, None, ["MAE", "F1"] + [f"AUPRC h{x}" for x in H] + ["Em.\\ F1", "Diss.\\ F1"], best=False)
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
    fig_cfgs = ["persistence", "hist_avg", "gwn_map", "dcrnn", "stgcn", "zs_chronos-bolt-small", "fm_mlp", "fm_gat_map"]
    if len(ld_mean):
        fig_learning_curve(ld_mean, [H[0], H[-1]], os.path.join(fdir, "learning_curve"), plt)
    if len(main_mean):
        fig_horizon(main_mean, fig_cfgs, H, os.path.join(fdir, "auprc_vs_horizon"), plt)
        fig_transitions(main_mean, fig_cfgs, [H[0], H[-1]], os.path.join(fdir, "transition_f1"), plt)
    # maps from precomputed per-segment MAE (no npz needed locally)
    psc = os.path.join(tdir, "per_segment_mae.csv")
    if os.path.exists(psc) and os.path.exists(a.segments):
        segs = pd.read_parquet(a.segments, columns=["seg_id", "geometry_wkt"]).set_index("seg_id").sort_index()
        pairs = [("fm_gat_map_s0", "fm_mlp_map_s0", "Chronos+GAT minus Chronos+MLP"),
                 ("fm_gat_map_s0", "gwn_map_s0", "Chronos+GAT minus GWN (road graph)")]
        for hh in (H[0], H[-1]):
            diff_maps_from_csv(psc, segs, [(x, y, f"{t}, {hh * MIN_PER_STEP} min ahead") for x, y, t in pairs],
                               hh, fdir, tdir, plt)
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
