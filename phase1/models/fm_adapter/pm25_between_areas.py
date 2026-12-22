"""E8c: between-area check. Do sensors with more traffic nearby have worse air ON AVERAGE? (CPU, seconds)

  python -m models.fm_adapter.pm25_between_areas          # from phase1/

Per sensor (7 usable OpenAQ sensors, 1.5 km zones from output2/external/pm25_zones/):
  * mean / median PM2.5 over all hours with PM2.5, and over the PAIRED hours (PM2.5 and zone traffic both present)
  * mean congestion_score and mean congested_length_share (length-weighted red/dark-red share of the seen road
    length) of the zone, over the paired hours. Both come from zone_hourly.parquet, which aggregates only valid
    cells (frac_observed >= 0.5, non-masked segments); hours without traffic are NaN and are never filled.
  * roads within 1.5 km (count, non-masked count, total length), nearest road distance, provider / instrument
  * hour-anomaly version: for every hour, subtract the city-wide mean PM2.5 over the sensors reporting that hour,
    then average per sensor over its paired hours (compares sensors on the same hours; removes season/day effects).
Across the 7 sensors: Pearson and Spearman correlation with an EXACT permutation p-value (all 7! = 5040
assignments, two-sided). n = 7: very low power; association only.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd

PHASE1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O2 = os.path.join(PHASE1, "output2")


def spearman(x, y):
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def exact_perm_p(x, y, f):
    obs = f(x, y)
    perms = np.array([f(x, np.asarray(p)) for p in itertools.permutations(y)])
    return obs, float(np.mean(np.abs(perms) >= abs(obs) - 1e-12)), len(perms)


def main():
    out = os.path.join(PHASE1, "results", "E8c_pm25_between_areas")
    os.makedirs(out, exist_ok=True)
    z = pd.read_parquet(os.path.join(O2, "external", "pm25_zones", "zone_hourly.parquet"))
    s2s = pd.read_parquet(os.path.join(O2, "external", "pm25_zones", "segment_to_sensor.parquet"))
    seg = pd.read_parquet(os.path.join(O2, "graph", "segments.parquet"), columns=["seg_id", "length_m", "road_type"])
    loc = pd.read_csv(os.path.join(O2, "external", "openaq", "locations.csv"))

    z["ts"] = pd.to_datetime(z["timestamp"])
    has_pm = z["pm25_ugm3"].notna()
    paired = has_pm & z["congestion_score"].notna() & z["congested_length_share"].notna()
    # city-wide hourly mean over reporting sensors -> anomaly
    city = z[has_pm].groupby("ts")["pm25_ugm3"].agg(["mean", "count"])
    z = z.join(city, on="ts")
    z["pm25_anom"] = np.where(z["count"] >= 3, z["pm25_ugm3"] - z["mean"], np.nan)

    zones = s2s[s2s["radius_km"] == 1.5].merge(seg, on="seg_id", how="left")
    rows = []
    for sid, g in z.groupby("sensor_id"):
        gp = g[paired.loc[g.index]]
        zz = zones[zones["sensor_id"] == sid]
        l = loc[loc["location_id"] == sid].iloc[0]
        rows.append({
            "sensor_id": sid, "sensor_name": g["sensor_name"].iloc[0],
            "provider": l["provider"], "instrument": l["instrument"], "owner": l["owner"],
            "reference_monitor": bool(l["is_reference_monitor"]), "lat": l["lat"], "lon": l["lon"],
            "hours_pm25": int(g["pm25_ugm3"].notna().sum()),
            "pm25_mean_all_hours": g["pm25_ugm3"].mean(), "pm25_median_all_hours": g["pm25_ugm3"].median(),
            "hours_paired": int(len(gp)),
            "pm25_mean_paired": gp["pm25_ugm3"].mean(), "pm25_median_paired": gp["pm25_ugm3"].median(),
            "pm25_anom_mean_paired": gp["pm25_anom"].mean(),
            "hours_paired_with_anom": int(gp["pm25_anom"].notna().sum()),
            "congestion_score_mean": gp["congestion_score"].mean(),
            "red_share_len_weighted_mean": gp["congested_length_share"].mean(),
            "mean_frac_observed": gp["mean_frac_observed"].mean(),
            "n_roads_1p5km": int(len(zz)), "n_roads_1p5km_unmasked": int((~zz["always_mask"]).sum()),
            "road_km_1p5km": zz["length_m"].sum() / 1000,
            "nearest_road_km": zz["distance_km"].min(),
            "share_motorway_trunk_primary_len": zz.loc[zz["road_type"].isin(["motorway", "trunk", "primary"]),
                                                       "length_m"].sum() / max(zz["length_m"].sum(), 1),
        })
    t = pd.DataFrame(rows).sort_values("congestion_score_mean").reset_index(drop=True)
    t.to_csv(os.path.join(out, "per_sensor.csv"), index=False, float_format="%.4f")

    tests = []
    for xcol in ("congestion_score_mean", "red_share_len_weighted_mean"):
        for ycol, label in (("pm25_mean_paired", "raw"), ("pm25_anom_mean_paired", "hour_anomaly"),
                            ("pm25_mean_all_hours", "raw_all_pm25_hours")):
            x, y = t[xcol].to_numpy(), t[ycol].to_numpy()
            for name, f in (("pearson", pearson), ("spearman", spearman)):
                r, p, n_perm = exact_perm_p(x, y, f)
                tests.append({"x": xcol, "y": ycol, "version": label, "method": name, "r": r,
                              "p_exact_perm_two_sided": p, "n_sensors": len(t), "n_permutations": n_perm})
    tt = pd.DataFrame(tests)
    tt.to_csv(os.path.join(out, "correlations.csv"), index=False, float_format="%.4f")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    names = {4618814: "Gulberg III", 4568423: "Model Town", 4566427: "Johar Town", 4527173: "DHA (Learning Alliance)",
             4527306: "DHA (FMD Research Ctr)", 4700982: "Samanabad", 4757305: "Forman Christian College"}
    short = {r.sensor_id: names.get(r.sensor_id, r.sensor_name[:20]) for r in t.itertuples()}
    for ax, ycol, ttl in ((axes[0], "pm25_mean_paired", "(a) mean PM2.5"),
                          (axes[1], "pm25_anom_mean_paired", "(b) mean PM2.5 anomaly vs city-wide hourly mean")):
        ax.scatter(t["congestion_score_mean"], t[ycol], s=28, color="#3b6ea5", zorder=3)
        for r in t.itertuples():
            right = r.congestion_score_mean > t["congestion_score_mean"].median()
            ax.annotate(short[r.sensor_id], (r.congestion_score_mean, getattr(r, ycol)), fontsize=6.5,
                        xytext=(-4 if right else 4, 3), textcoords="offset points", ha="right" if right else "left")
        rs = tt[(tt.x == "congestion_score_mean") & (tt.y == ycol) & (tt.method == "spearman")].iloc[0]
        rp = tt[(tt.x == "congestion_score_mean") & (tt.y == ycol) & (tt.method == "pearson")].iloc[0]
        ax.set_title(f"{ttl}\nSpearman {rs.r:+.2f} (p={rs.p_exact_perm_two_sided:.2f}), "
                     f"Pearson {rp.r:+.2f} (p={rp.p_exact_perm_two_sided:.2f}), n=7", fontsize=8)
        ax.set_xlabel("mean congestion score of roads within 1.5 km", fontsize=8)
        ax.set_ylabel("µg/m³", fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
        if ycol == "pm25_anom_mean_paired":
            ax.axhline(0, color="grey", lw=0.8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"pm25_vs_congestion_between_sensors.{ext}"), dpi=200)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump({"per_sensor": t.to_dict("records"), "correlations": tests}, fh, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(t[["sensor_name", "hours_pm25", "hours_paired", "pm25_mean_all_hours", "pm25_median_all_hours",
             "pm25_mean_paired", "pm25_anom_mean_paired", "congestion_score_mean", "red_share_len_weighted_mean",
             "n_roads_1p5km", "road_km_1p5km", "nearest_road_km"]].round(3).to_string())
    print(tt.round(3).to_string())


if __name__ == "__main__":
    main()
