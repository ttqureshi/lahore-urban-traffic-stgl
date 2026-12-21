"""E8b: does recent traffic help forecast PM2.5? (CPU, ~minutes)

  python -m models.fm_adapter.pm25_fm --zone_hourly phase1/output2/external/pm25_zones/zone_hourly.parquet \
      --split phase1/output2/model_input/split.json --out phase1/results/E8b_pm25

Part A, forecasting: Chronos-2 zero-shot forecasts of pm25_ugm3 at +1, +3, +6 h for the 7 sensors,
rolling origins over the VAL and TEST days (same day split as the traffic models). Configurations,
all with PAST-only covariates (values up to the origin hour):
  none             target history only
  weather          + boundary_layer_height_m, wind_speed_10m_kmh, relative_humidity_2m_pct, rain_mm
  traffic          + zone congestion_score, congested_length_share
  weather+traffic  both
  (--future_weather adds 'weather+traffic+fw': weather also given for the forecast hours as a known
   future covariate. This uses observed weather in place of a weather forecast, i.e. an optimistic
   upper bound; it is labelled as such.)
Missing values (no screenshot in the hour, boundary-layer-height gap, missing PM2.5) stay NaN;
Chronos-2 masks them. Metrics: MAE / RMSE per horizon on hours with observed PM2.5, plus a
persistence reference (last observed PM2.5) for scale.

Part B, association: pooled OLS of PM2.5 on lagged zone congestion with weather controls and
hour-of-day and sensor fixed effects (+ a date fixed-effect variant), SEs clustered by date.
This is an ASSOCIATION, not a causal effect: congestion is a relative Google colour state, sensors
are low-cost and humidity-sensitive, and unobserved emissions (burning, dust, industry) co-vary.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

WEATHER = ["boundary_layer_height_m", "wind_speed_10m_kmh", "relative_humidity_2m_pct", "rain_mm"]
TRAFFIC = ["congestion_score", "congested_length_share"]


def get_args(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # phase1/
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zone_hourly", default=os.path.join(here, "output2", "external", "pm25_zones", "zone_hourly.parquet"))
    p.add_argument("--split", default=os.path.join(here, "output2", "model_input", "split.json"))
    p.add_argument("--out", default=os.path.join(here, "results", "E8b_pm25"))
    p.add_argument("--model", default="amazon/chronos-2")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6])
    p.add_argument("--context", type=int, default=512, help="hours of history per forecast")
    p.add_argument("--stride", type=int, default=1, help="hours between forecast origins")
    p.add_argument("--configs", nargs="+", default=["none", "weather", "traffic", "weather+traffic"])
    p.add_argument("--future_weather", action="store_true")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default=None)
    p.add_argument("--skip_forecast", action="store_true")
    return p.parse_args(argv)


def load(path):
    d = pd.read_parquet(path)
    d["ts"] = pd.to_datetime(d["timestamp"])
    d = d.sort_values(["sensor_id", "ts"]).reset_index(drop=True)
    d["date"] = d["ts"].dt.strftime("%Y-%m-%d")
    d["hour"] = d["ts"].dt.hour
    return d


def wide(d, col):
    return d.pivot(index="ts", columns="sensor_id", values=col).sort_index()


# ------------------------------------------------------------------ forecasting
def forecast(a, d, split_days, log):
    import torch
    from chronos import BaseChronosPipeline
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipe = BaseChronosPipeline.from_pretrained(a.model, device_map=dev, dtype=torch.float32)
    y = wide(d, "pm25_ugm3")
    covs = {c: wide(d, c) for c in WEATHER + TRAFFIC}
    ts = y.index
    sensors = list(y.columns)
    Hm = max(a.horizons)
    cfgs = list(a.configs) + (["weather+traffic+fw"] if a.future_weather else [])
    rows, per_sensor = [], []
    for sp in a.splits:
        days = set(split_days[sp])
        origins = [i for i in range(len(ts)) if ts[i].strftime("%Y-%m-%d") in days and i + 1 < len(ts)][::a.stride]
        origins = [i for i in origins if i >= 24]
        log(f"{sp}: {len(origins)} origins x {len(sensors)} sensors")
        truth = np.full((len(origins), len(sensors), len(a.horizons)), np.nan)
        for oi, i in enumerate(origins):
            for hi, h in enumerate(a.horizons):
                if i + h < len(ts):
                    truth[oi, :, hi] = y.iloc[i + h].to_numpy()
        # persistence reference: last observed PM2.5 at or before the origin
        yf = y.ffill()
        pers = np.stack([np.repeat(yf.iloc[i].to_numpy()[:, None], len(a.horizons), 1) for i in origins])
        preds = {"persistence": pers}
        for cfg in cfgs:
            t0 = time.time()
            use = (WEATHER if "weather" in cfg else []) + (TRAFFIC if "traffic" in cfg else [])
            items, keys = [], []
            for oi, i in enumerate(origins):
                lo = max(0, i + 1 - a.context)
                for si, s in enumerate(sensors):
                    tgt = y[s].iloc[lo:i + 1].to_numpy(np.float32)
                    if not np.isfinite(tgt).any():
                        continue
                    it = {"target": tgt}
                    if use:
                        it["past_covariates"] = {c: covs[c][s].iloc[lo:i + 1].to_numpy(np.float32) for c in use}
                        if cfg.endswith("+fw"):
                            fut = {}
                            for c in WEATHER:
                                v = covs[c][s].iloc[i + 1:i + 1 + Hm].to_numpy(np.float32)
                                fut[c] = np.pad(v, (0, Hm - len(v)), constant_values=np.nan)
                            it["future_covariates"] = fut
                    items.append(it); keys.append((oi, si))
            out = np.full_like(truth, np.nan)
            for b0 in range(0, len(items), 512):
                q, mean = pipe.predict_quantiles(items[b0:b0 + 512], prediction_length=Hm, quantile_levels=[0.5],
                                                 batch_size=a.batch_size)
                for (oi, si), qq in zip(keys[b0:b0 + 512], q):
                    med = qq.float().cpu().numpy()[0, :, 0]          # (Hm,)
                    out[oi, si] = med[[h - 1 for h in a.horizons]]
            preds[cfg] = out
            log(f"  {sp} {cfg}: {len(items)} forecasts in {time.time() - t0:.0f}s")
        for name, pr in preds.items():
            for hi, h in enumerate(a.horizons):
                tr, pp = truth[..., hi], pr[..., hi]
                ok = np.isfinite(tr) & np.isfinite(pp)
                e = pp[ok] - tr[ok]
                rows.append({"split": sp, "config": name, "horizon_h": h, "n": int(ok.sum()),
                             "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean()))})
                for si, s in enumerate(sensors):
                    oks = ok[:, si]
                    if oks.any():
                        es = pp[oks, si] - tr[oks, si]
                        per_sensor.append({"split": sp, "config": name, "horizon_h": h, "sensor_id": s,
                                           "n": int(oks.sum()), "mae": float(np.abs(es).mean())})
    return pd.DataFrame(rows), pd.DataFrame(per_sensor)


# ------------------------------------------------------------------ regression
def panel_regression(d, log):
    import statsmodels.formula.api as smf
    d = d.copy()
    g = d.groupby("sensor_id")
    for c in TRAFFIC:
        for L in (1, 2, 3):
            d[f"{c}_lag{L}"] = g[c].shift(L)
        d[f"{c}_lag1_3"] = d[[f"{c}_lag{L}" for L in (1, 2, 3)]].mean(axis=1, skipna=False)
    d["log_blh"] = np.log(d["boundary_layer_height_m"].clip(lower=10))
    d["rh"] = d["relative_humidity_2m_pct"]; d["wind"] = d["wind_speed_10m_kmh"]; d["rain"] = d["rain_mm"]
    d["temp"] = d["temperature_2m_degC"]
    rows = []
    for c in TRAFFIC:
        for lag in ("lag1", "lag2", "lag3", "lag1_3"):
            x = f"{c}_{lag}"
            for fe_name, fe in (("hour+sensor", "C(hour) + C(sensor_id)"),
                                ("hour+sensor+date", "C(hour) + C(sensor_id) + C(date)")):
                cols = ["pm25_ugm3", x, "log_blh", "wind", "rh", "rain", "temp", "hour", "sensor_id", "date"]
                dd = d[cols].dropna()
                if len(dd) < 100:
                    continue
                f = f"pm25_ugm3 ~ {x} + log_blh + wind + rh + rain + temp + {fe}"
                m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["date"])[0]})
                b, se = m.params[x], m.bse[x]
                lo, hi = m.conf_int().loc[x]
                rows.append({"traffic_var": c, "lag": lag, "fixed_effects": fe_name, "n": int(m.nobs),
                             "n_dates": int(dd["date"].nunique()), "coef": b, "se_cluster_date": se,
                             "ci95_lo": lo, "ci95_hi": hi, "p": m.pvalues[x],
                             "effect_per_0.1": 0.1 * b, "ci95_per_0.1": f"[{0.1 * lo:.2f}, {0.1 * hi:.2f}]",
                             "r2": m.rsquared, "coef_log_blh": m.params["log_blh"], "coef_wind": m.params["wind"],
                             "coef_rh": m.params["rh"]})
                log(f"  {x:32s} FE={fe_name:17s} n={int(m.nobs)} coef={b:8.2f} 95%CI [{lo:.2f},{hi:.2f}] p={m.pvalues[x]:.3g}")
    return pd.DataFrame(rows)


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    log = lambda *m: print(time.strftime("%H:%M:%S"), *m, flush=True)  # noqa: E731
    d = load(a.zone_hourly)
    with open(a.split) as fh:
        sj = json.load(fh)
    split_days = {k: sj[k]["days"] for k in ("train", "val", "test")}
    log(f"zone_hourly: {len(d)} rows, {d['sensor_id'].nunique()} sensors; pm25 observed {d['pm25_ugm3'].notna().mean():.1%}, "
        f"traffic observed {d['congestion_score'].notna().mean():.1%}, BLH observed {d['boundary_layer_height_m'].notna().mean():.1%}")
    log("Part B: panel regression (association only)")
    reg = panel_regression(d, log)
    reg.to_csv(os.path.join(a.out, "panel_regression.csv"), index=False)
    if not a.skip_forecast:
        log("Part A: Chronos-2 forecasting")
        fc, ps = forecast(a, d, split_days, log)
        fc.to_csv(os.path.join(a.out, "forecast_metrics.csv"), index=False)
        ps.to_csv(os.path.join(a.out, "forecast_metrics_per_sensor.csv"), index=False)
        piv = fc.pivot_table(index=["split", "config"], columns="horizon_h", values=["mae", "rmse"])
        log("\n" + piv.round(2).to_string())
    with open(os.path.join(a.out, "args.json"), "w") as fh:
        json.dump(vars(a), fh, indent=1)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
