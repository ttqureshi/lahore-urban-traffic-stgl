"""
build_model_input.py: build model-ready arrays for the spatio-temporal traffic models.

Reads   phase1/output2/{traffic,traffic_runs,clean,graph,external/weather}
Writes  phase1/output2/model_input/   (nothing else in output2 is touched)

Time axis: one step = one usable screenshot (clean/screenshot_flags.parquet usable == True), sorted by time.
Each combined day file (traffic_<day>.parquet, runs_<day>.parquet) is read exactly once. Big arrays
(X.npy, mask.npy) are streamed to disk in time order (npy header + raw rows), so memory stays at one day.

Usage:
  python phase1/build_model_input.py                 # full build
  python phase1/build_model_input.py --days 2 --out <dir>   # quick test on the first 2 days
"""
import argparse
import json
import os
import shutil
import tempfile
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "output2")
N = 4577
TZ = "Asia/Karachi"
GAP_NEW_RUN_MIN = 45.0
OBS_MIN = 0.5
QUARTER = 0.25

FEATURES = [
    ("frac_observed", "share of the segment length where a Google traffic line was seen (0-1)"),
    ("frac_free", "share of full length drawn green = observed - moderate - heavy - severe"),
    ("frac_moderate", "share of full length drawn orange (level 2)"),
    ("frac_heavy", "share of full length drawn red (level 3)"),
    ("frac_severe", "share of full length drawn dark red (level 4)"),
    ("cong_score", "(moderate + 2*heavy + 3*severe) / (3*observed): 0 all green .. 1 all dark red; NaN if observed < 0.5"),
    ("red_share", "(heavy + severe) / observed: share of the SEEN length that is red or dark red; NaN if observed < 0.5"),
    ("down_red", "share of the last 25% of the segment (downstream end, near the junction it drives into) that is level 3/4, among the observed length there; NaN if < half of that quarter is observed"),
    ("up_red", "same as down_red for the first 25% of the segment (upstream end, where traffic enters)"),
    ("red_from_frac", "from_frac (0-1 along the segment) of the most upstream red/dark-red stretch; NaN if none"),
    ("red_to_frac", "to_frac (0-1) of the most downstream red/dark-red stretch; NaN if none"),
    ("n_red_runs", "number of red stretches (adjacent level-3 and level-4 runs merged into one); 0 if none and observed >= 0.5; NaN if observed < 0.5"),
]
F = len(FEATURES)
ROAD_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary"]
WEATHER_COLS = ["precipitation_mm", "rain_mm", "temperature_2m_degC", "relative_humidity_2m_pct",
                "wind_speed_10m_kmh", "cloud_cover_pct"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class NpyStream:
    """Write a C-order .npy file row block by row block (same bytes a memmap would hold)."""

    def __init__(self, path, shape, dtype):
        self.path, self.shape, self.dtype = path, tuple(shape), np.dtype(dtype)
        self.f = open(path, "wb")
        np.lib.format.write_array_header_1_0(
            self.f, {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False, "shape": self.shape})
        self.rows = 0

    def write(self, block):
        block = np.ascontiguousarray(block, dtype=self.dtype)
        assert block.shape[1:] == self.shape[1:]
        self.f.write(block.tobytes())
        self.rows += block.shape[0]

    def close(self):
        self.f.close()
        assert self.rows == self.shape[0], (self.path, self.rows, self.shape)


X_PART_STEPS = 1800   # 1800 x 4577 x 12 x 2 B = 197.7 MB per part (Drive refuses ~1 GB files)


def check_persists(path, size, wait_s=5):
    """Google Drive may delete a file after it is written: re-stat after a few seconds."""
    time.sleep(wait_s)
    if not os.path.exists(path) or os.path.getsize(path) != size:
        sys.exit(f"STOP: {path} vanished or changed size after writing (Drive removed it?)")


class PartedNpyStream:
    """Write a (T, ...) array as consecutive .npy parts of at most `part_steps` rows each,
    in time order, one open file at a time. Each finished part is re-checked on disk."""

    def __init__(self, out, stem, shape, dtype, part_steps, verify=True):
        self.out, self.stem, self.shape, self.dtype = out, stem, tuple(shape), np.dtype(dtype)
        self.part_steps, self.verify = part_steps, verify
        T = self.shape[0]
        self.bounds = [(a, min(a + part_steps, T)) for a in range(0, T, part_steps)]
        self.parts, self.cur, self.k = [], None, -1
        self.t = 0

    def _open_next(self):
        self.k += 1
        t0, t1 = self.bounds[self.k]
        fn = f"{self.stem}_part_{self.k:03d}.npy"
        self.cur = NpyStream(os.path.join(self.out, fn), (t1 - t0,) + self.shape[1:], self.dtype)
        self.parts.append({"file": fn, "t0": t0, "t1": t1})

    def _close_cur(self):
        self.cur.close()
        size = os.path.getsize(self.cur.path)
        if self.verify:
            check_persists(self.cur.path, size)
        self.parts[-1]["bytes"] = size
        log(f"  wrote {self.parts[-1]['file']} t=[{self.parts[-1]['t0']},{self.parts[-1]['t1']}) "
            f"{size / 1e6:.1f} MB, still on disk after re-check")
        self.cur = None

    def write(self, block):
        i = 0
        while i < len(block):
            if self.cur is None:
                self._open_next()
            t1 = self.bounds[self.k][1]
            take = min(len(block) - i, t1 - self.t)
            self.cur.write(block[i:i + take])
            i += take
            self.t += take
            if self.t == t1:
                self._close_cur()

    def close(self):
        assert self.t == self.shape[0] and self.cur is None, (self.t, self.shape)


def read_parquet_retry(path, columns, tries=4):
    """Drive streaming sometimes fails a read transiently: retry a few times."""
    for k in range(tries):
        try:
            return pd.read_parquet(path, columns=columns)
        except OSError as e:
            if k == tries - 1:
                raise
            log(f"  read failed ({type(e).__name__}: {str(e)[:120]}), retry {k + 1} in {10 * (k + 1)}s")
            time.sleep(10 * (k + 1))


def read_day(day, cols_t, cols_r):
    t0 = time.time()
    tr = read_parquet_retry(os.path.join(R, "traffic", f"traffic_{day}.parquet"), cols_t)
    ru = read_parquet_retry(os.path.join(R, "traffic_runs", f"runs_{day}.parquet"), cols_r)
    return day, tr, ru, time.time() - t0


def ts_ms(series):
    """tz-aware timestamp series -> int64 epoch ms (UTC)."""
    s = series.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.values.astype("datetime64[ms]").astype(np.int64)


def day_features(tr, ru, day_times_ms):
    """Return X block (Td, N, F) float32 for one day. day_times_ms = sorted usable screenshot times of the day."""
    Td = len(day_times_ms)
    X = np.full((Td, N, F), np.nan, np.float32)

    # ---- traffic shares -------------------------------------------------------------------------------
    tms = ts_ms(tr["timestamp"])
    ti = np.searchsorted(day_times_ms, tms)
    ti_c = np.minimum(ti, Td - 1)
    ok = day_times_ms[ti_c] == tms
    tr = tr[ok]
    ti = ti_c[ok]
    seg = tr["seg_id"].to_numpy(np.int64)
    obs = tr["frac_observed"].to_numpy(np.float32)
    m = tr["frac_moderate"].to_numpy(np.float32)
    h = tr["frac_heavy"].to_numpy(np.float32)
    s = tr["frac_severe"].to_numpy(np.float32)
    good = obs >= OBS_MIN
    with np.errstate(invalid="ignore", divide="ignore"):
        cong = np.where(good, (m + 2 * h + 3 * s) / (3 * obs), np.nan)
        red = np.where(good, (h + s) / obs, np.nan)
    X[ti, seg, 0] = obs
    X[ti, seg, 1] = np.maximum(obs - m - h - s, 0)   # tiny negative float noise clipped to 0
    X[ti, seg, 2] = m
    X[ti, seg, 3] = h
    X[ti, seg, 4] = s
    X[ti, seg, 5] = cong
    X[ti, seg, 6] = red
    n_cells_seen = len(tr)

    # ---- runs -----------------------------------------------------------------------------------------
    rms = ts_ms(ru["timestamp"])
    ri = np.searchsorted(day_times_ms, rms)
    ri_c = np.minimum(ri, Td - 1)
    rok = day_times_ms[ri_c] == rms
    ri = ri_c[rok]
    rseg = ru["seg_id"].to_numpy(np.int64)[rok]
    run = ru["run"].to_numpy(np.int32)[rok]
    ff = ru["from_frac"].to_numpy(np.float64)[rok]
    tf = ru["to_frac"].to_numpy(np.float64)[rok]
    lv = ru["level"].to_numpy(np.int8)[rok]
    key = ri * N + rseg
    K = Td * N
    isobs = lv > 0
    isred = lv >= 3

    for fidx, (a, b) in ((7, (1 - QUARTER, 1.0)), (8, (0.0, QUARTER))):
        ov = np.clip(np.minimum(tf, b) - np.maximum(ff, a), 0, None)
        o = np.bincount(key, weights=ov * isobs, minlength=K)
        r = np.bincount(key, weights=ov * isred, minlength=K)
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where(o >= 0.5 * QUARTER - 1e-9, r / o, np.nan)
        X[..., fidx] = val.reshape(Td, N)

    # red stretches: sort red runs by (key, run); a new stretch starts unless previous red run is run-1 of same key
    sel = np.flatnonzero(isred)
    k_r, run_r, ff_r, tf_r = key[sel], run[sel], ff[sel], tf[sel]
    order = np.lexsort((run_r, k_r))
    k_r, run_r, ff_r, tf_r = k_r[order], run_r[order], ff_r[order], tf_r[order]
    new = np.ones(len(k_r), bool)
    if len(k_r) > 1:
        new[1:] = (k_r[1:] != k_r[:-1]) | (run_r[1:] != run_r[:-1] + 1)
    nstretch = np.bincount(k_r, weights=new, minlength=K).reshape(Td, N)
    rfrom = np.full(K, np.nan)
    rto = np.full(K, np.nan)
    # first/last per key (sorted by run along the segment)
    first = np.ones(len(k_r), bool)
    last = np.ones(len(k_r), bool)
    if len(k_r) > 1:
        first[1:] = k_r[1:] != k_r[:-1]
        last[:-1] = k_r[1:] != k_r[:-1]
    rfrom[k_r[first]] = ff_r[first]
    rto[k_r[last]] = tf_r[last]
    X[..., 9] = rfrom.reshape(Td, N)
    X[..., 10] = rto.reshape(Td, N)
    obs_grid = X[..., 0]
    X[..., 11] = np.where(obs_grid >= OBS_MIN, nstretch, np.nan)
    return X, n_cells_seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0, help="only the first N days (test)")
    ap.add_argument("--out", default=os.path.join(R, "model_input"))
    ap.add_argument("--only-x", action="store_true",
                    help="rebuild only the X parts (+ X_index.json, split.json, report); other files are left as they are")
    ap.add_argument("--part-steps", type=int, default=X_PART_STEPS)
    ap.add_argument("--no-verify", action="store_true", help="skip the re-stat of each X part (local disks)")
    args = ap.parse_args()
    T0 = time.time()
    out = args.out
    os.makedirs(out, exist_ok=True)
    log("output ->", out)
    free_gb = shutil.disk_usage(out).free / 1e9
    log(f"free disk at output: {free_gb:.1f} GB")
    # with --only-x every non-X file goes to a throwaway folder, so the existing ones stay untouched
    side = out if not args.only_x else tempfile.mkdtemp(prefix="mi_side_")

    # ---- time axis ------------------------------------------------------------------------------------
    sf = pd.read_parquet(os.path.join(R, "clean", "screenshot_flags.parquet"), columns=["timestamp", "usable"])
    sf = sf[sf["usable"]].sort_values("timestamp").reset_index(drop=True)
    sf["day"] = sf["timestamp"].dt.strftime("%Y-%m-%d")
    days_all = sorted(sf["day"].unique())
    if args.days:
        days_all = days_all[:args.days]
        sf = sf[sf["day"].isin(days_all)].reset_index(drop=True)
    T = len(sf)
    times = ts_ms(sf["timestamp"])
    assert np.all(np.diff(times) > 0)
    gap = np.full(T, np.nan, np.float32)
    gap[1:] = np.diff(times) / 60000.0
    segid = np.cumsum(np.r_[True, gap[1:] > GAP_NEW_RUN_MIN]).astype(np.int32) - 1
    log(f"T={T} usable screenshots over {len(days_all)} days; {segid.max() + 1} contiguous runs")
    need_gb = T * N * F * 2 / 1e9 + T * N / 1e9
    log(f"X.npy will be {T * N * F * 2 / 1e9:.2f} GB; total big arrays {need_gb:.2f} GB")
    if need_gb + 0.5 > free_gb:
        sys.exit("not enough disk space")
    np.save(os.path.join(side, "times.npy"), times)
    np.save(os.path.join(side, "gap_before_min.npy"), gap)
    np.save(os.path.join(side, "segment_id.npy"), segid)
    pd.DataFrame({"t": np.arange(T), "timestamp_local": sf["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S%z"),
                  "day": sf["day"], "epoch_ms": times, "gap_before_min": gap, "segment_id": segid}
                 ).to_csv(os.path.join(side, "times_local.csv"), index=False)

    # ---- time features --------------------------------------------------------------------------------
    lt = sf["timestamp"].dt.tz_convert(TZ)
    tod = (lt.dt.hour * 3600 + lt.dt.minute * 60 + lt.dt.second).to_numpy() / 86400.0
    dow = lt.dt.dayofweek.to_numpy() / 7.0
    tfe = np.stack([np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod),
                    np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)], 1).astype(np.float32)
    np.save(os.path.join(side, "time_feats.npy"), tfe)

    # ---- static ---------------------------------------------------------------------------------------
    segs = pd.read_parquet(os.path.join(R, "graph", "segments.parquet")).sort_values("seg_id").reset_index(drop=True)
    sst = pd.read_parquet(os.path.join(R, "graph", "segments_static.parquet")).sort_values("seg_id").reset_index(drop=True)
    sfl = pd.read_parquet(os.path.join(R, "clean", "segment_flags.parquet")).sort_values("seg_id").reset_index(drop=True)
    assert (segs.seg_id.values == np.arange(N)).all() and (sst.seg_id.values == np.arange(N)).all()
    assert (sfl.seg_id.values == np.arange(N)).all()
    assert set(segs.road_type.unique()) <= set(ROAD_TYPES), segs.road_type.unique()
    cols, names = [np.log(segs.length_m.to_numpy())], ["log_length_m"]
    for rt in ROAD_TYPES:
        cols.append((segs.road_type == rt).to_numpy()); names.append(f"road_type_{rt}")
    for c in ["oneway", "bridge", "tunnel"]:
        cols.append(segs[c].to_numpy()); names.append(c)
    cols.append(sst.direction_observed.to_numpy()); names.append("direction_observed")
    cols.append(sst.frac_in_image.to_numpy()); names.append("frac_in_image")
    cols.append(segs.google_coverage.to_numpy()); names.append("google_coverage")
    static = np.stack([np.asarray(c, np.float32) for c in cols], 1)
    np.save(os.path.join(side, "static.npy"), static)
    json.dump({"names": names, "notes": "log_length_m = natural log of length in metres; road_type_* one-hot; "
               "booleans as 0/1; frac_in_image and google_coverage are shares 0-1. Not standardised."},
              open(os.path.join(side, "static_features.json"), "w"), indent=1)
    node_keep = ~sfl.always_mask.to_numpy(bool)
    np.save(os.path.join(side, "node_keep.npy"), node_keep)

    # ---- graph ----------------------------------------------------------------------------------------
    ei = np.load(os.path.join(R, "graph", "edge_index.npy"))
    adj = pd.read_parquet(os.path.join(R, "graph", "adjacency.parquet"))
    assert ei.shape == (2, 8031), ei.shape
    assert (ei[0] == adj.src.values).all() and (ei[1] == adj.dst.values).all()
    assert ei.min() >= 0 and ei.max() <= N - 1
    np.save(os.path.join(side, "edge_index.npy"), ei.astype(np.int64))
    np.save(os.path.join(side, "edge_weight_dist_m.npy"), adj.dist_m.to_numpy(np.float32))

    # ---- weather --------------------------------------------------------------------------------------
    wh = pd.read_parquet(os.path.join(R, "external", "weather", "weather_hourly.parquet"),
                         columns=["cell_id", "timestamp"] + WEATHER_COLS)
    cells = np.sort(wh.cell_id.unique())
    assert len(cells) == 32
    hours_ms = np.unique(ts_ms(wh.timestamp))
    hi = {h: i for i, h in enumerate(hours_ms)}
    W = np.full((len(hours_ms), len(cells), len(WEATHER_COLS)), np.nan, np.float32)
    W[np.searchsorted(hours_ms, ts_ms(wh.timestamp)), np.searchsorted(cells, wh.cell_id.values)] = \
        wh[WEATHER_COLS].to_numpy(np.float32)
    floor_ms = ts_ms(sf["timestamp"].dt.floor("h"))
    widx = np.array([hi.get(x, -1) for x in floor_ms])
    weather = np.full((T, len(cells), len(WEATHER_COLS)), np.nan, np.float32)
    weather[widx >= 0] = W[widx[widx >= 0]]
    np.save(os.path.join(side, "weather.npy"), weather)
    s2c = pd.read_parquet(os.path.join(R, "external", "weather", "segment_to_weather_cell.parquet")).sort_values("seg_id")
    assert (s2c.seg_id.values == np.arange(N)).all()
    seg_to_cell = np.searchsorted(cells, s2c.cell_id.values).astype(np.int64)
    assert (cells[seg_to_cell] == s2c.cell_id.values).all()
    np.save(os.path.join(side, "seg_to_cell.npy"), seg_to_cell)
    json.dump({"names": WEATHER_COLS, "cell_ids": cells.tolist(),
               "notes": "weather[t, c, w]: hour containing screenshot t (floor to the hour), cell row c "
                        "(cell_id = cell_ids[c]); segment n uses weather[:, seg_to_cell[n]]. "
                        "Open-Meteo ECMWF IFS model values; precipitation/rain = mm in the preceding hour."},
              open(os.path.join(side, "weather_features.json"), "w"), indent=1)
    log(f"weather: {(widx < 0).sum()} steps without a weather hour")

    json.dump({"features": [{"index": i, "name": n, "meaning": d} for i, (n, d) in enumerate(FEATURES)],
               "dtype": "float16", "missing": "NaN (never filled)"},
              open(os.path.join(side, "features.json"), "w"), indent=1)

    # ---- X and mask: day by day -----------------------------------------------------------------------
    old = [fn for fn in os.listdir(out) if fn.startswith("X_part_") or fn == "X.npy"]
    for fn in old:
        os.remove(os.path.join(out, fn))
    Xs = PartedNpyStream(out, "X", (T, N, F), np.float16, args.part_steps, verify=not args.no_verify)
    Ms = NpyStream(os.path.join(side, "mask.npy"), (T, N), np.bool_)
    day_lo = {d: i for i, d in reversed(list(enumerate(sf["day"])))}
    day_n = sf["day"].value_counts().to_dict()
    nan_cnt = np.zeros(F, np.int64)
    mask_cnt_t = np.zeros(T, np.int64)
    thr_list = (0.2, 0.5)
    trans = {thr: dict(gg=0, gr=0, rr=0, rg=0) for thr in thr_list}
    base_red = {thr: 0 for thr in thr_list}
    n_masked = 0
    prev = None  # (t, mask row, red row)
    cross = {}
    cols_t = ["timestamp", "seg_id", "frac_observed", "frac_moderate", "frac_heavy", "frac_severe"]
    cols_r = ["timestamp", "seg_id", "run", "from_frac", "to_frac", "level"]
    read_s = 0.0
    with ThreadPoolExecutor(1) as ex:       # prefetch the next day while computing the current one
        fut = ex.submit(read_day, days_all[0], cols_t, cols_r)
        for di, day in enumerate(days_all):
            d, tr, ru, rs = fut.result()
            read_s += rs
            if di + 1 < len(days_all):
                fut = ex.submit(read_day, days_all[di + 1], cols_t, cols_r)
            lo, n = day_lo[day], day_n[day]
            X, ncells = day_features(tr, ru, times[lo:lo + n])
            del tr, ru
            if ncells != n * N:
                log(f"  WARNING {day}: {ncells} traffic rows for {n} usable screenshots (expected {n * N})")
            mask = (X[..., 0] >= OBS_MIN) & node_keep[None, :]
            Xs.write(X.astype(np.float16))
            Ms.write(mask)
            nan_cnt += np.isnan(X).sum((0, 1))
            mask_cnt_t[lo:lo + n] = mask.sum(1)
            red = X[..., 6]
            n_masked += mask.sum()
            for thr in thr_list:
                base_red[thr] += (red[mask] >= thr).sum()
            # transitions t -> t+1 inside contiguous runs, both cells masked
            for k in range(n):
                t = lo + k
                if prev is not None and prev[0] == t - 1 and segid[t] == segid[t - 1]:
                    both = prev[1] & mask[k]
                    a, b = prev[2][both], red[k][both]
                    for thr in thr_list:
                        ra, rb = a >= thr, b >= thr
                        tt = trans[thr]
                        tt["gg"] += int((~ra & ~rb).sum()); tt["gr"] += int((~ra & rb).sum())
                        tt["rr"] += int((ra & rb).sum()); tt["rg"] += int((ra & ~rb).sum())
                prev = (t, mask[k].copy(), red[k].copy())
            if day == "2025-06-11":
                tt = np.flatnonzero(times[lo:lo + n] == pd.Timestamp("2025-06-11 14:11:15", tz=TZ).value // 10**6)
                if len(tt):
                    cross = {FEATURES[i][0]: float(X[tt[0], 2, i]) for i in range(F)}
                    cross["mask"] = bool(mask[tt[0], 2])
            del X, mask, red
            log(f"{day}: {n} steps, read {rs:.1f}s, elapsed {time.time() - T0:.0f}s")
    Xs.close(); Ms.close()
    json.dump({"parts": Xs.parts, "shape": [T, N, F], "dtype": "float16", "axis": "time (t0 inclusive, t1 exclusive)",
               "features": [n for n, _ in FEATURES],
               "load": "from model_input_io import load_X; X = load_X(dir)   # or assemble_X(dir, out_path)"},
              open(os.path.join(out, "X_index.json"), "w"), indent=1)
    if args.only_x:
        shutil.rmtree(side, ignore_errors=True)

    # ---- split ----------------------------------------------------------------------------------------
    dcount = sf.groupby("day").size()
    cum = dcount.cumsum() / T
    days = list(dcount.index)
    i_tr = int(np.argmin(np.abs(cum.values - 0.70)))
    i_va = int(np.argmin(np.abs(cum.values - 0.80)))
    if i_va <= i_tr:
        i_va = min(i_tr + 1, len(days) - 1)
    parts = {"train": days[:i_tr + 1], "val": days[i_tr + 1:i_va + 1], "test": days[i_va + 1:]}
    split = {}
    for k, dl in parts.items():
        idx = np.flatnonzero(sf["day"].isin(dl).to_numpy())
        split[k] = {"first_day": dl[0] if dl else None, "last_day": dl[-1] if dl else None, "n_days": len(dl),
                    "t_start": int(idx[0]) if len(idx) else None, "t_end_exclusive": int(idx[-1] + 1) if len(idx) else None,
                    "n_steps": int(len(idx)), "share": round(len(idx) / T, 4), "days": dl}
    split["notes"] = "chronological split on day boundaries; ranges are [t_start, t_end_exclusive) on the time axis"
    json.dump(split, open(os.path.join(out, "split.json"), "w"), indent=1)

    # ---- report ---------------------------------------------------------------------------------------
    rep = []
    P = lambda *a: (rep.append(" ".join(str(x) for x in a)), print(*a, flush=True))
    P("=== shapes ===")
    for fn in sorted(os.listdir(out)):
        if fn.endswith(".npy") and not fn.startswith("X_part_"):
            a = np.load(os.path.join(out, fn), mmap_mode="r")
            P(f"{fn:24s} {str(a.shape):22s} {a.dtype}  {os.path.getsize(os.path.join(out, fn)) / 1e6:9.1f} MB")
    xs = sum(pp["bytes"] for pp in Xs.parts)
    P(f"{'X (parts, see X_index.json)':24s} {str((T, N, F)):22s} float16  {xs / 1e6:9.1f} MB in {len(Xs.parts)} parts")
    for pp in Xs.parts:
        P(f"  {pp['file']:22s} t=[{pp['t0']},{pp['t1']})  {pp['bytes'] / 1e6:7.1f} MB")
    P("=== NaN rate per feature (all T x N cells) ===")
    for i, (nm, _) in enumerate(FEATURES):
        P(f"  {i:2d} {nm:15s} {nan_cnt[i] / (T * N):.4f}")
    P("=== mask rate ===")
    P(f"  overall (all N): {mask_cnt_t.sum() / (T * N):.4f};  over kept nodes: {mask_cnt_t.sum() / (T * node_keep.sum()):.4f}")
    for k in ("train", "val", "test"):
        a, b = split[k]["t_start"], split[k]["t_end_exclusive"]
        if a is not None:
            P(f"  {k:5s}: {mask_cnt_t[a:b].sum() / ((b - a) * N):.4f} (all N)  {split[k]['first_day']}..{split[k]['last_day']}"
              f"  days={split[k]['n_days']} steps={split[k]['n_steps']} ({split[k]['share']:.3f})")
    for thr in thr_list:
        P(f"=== threshold red_share >= {thr} ===")
        P(f"  base rate among masked cells: {base_red[thr] / max(n_masked, 1):.4f}  ({base_red[thr]} / {n_masked})")
        tt = trans[thr]
        nr_from_g = tt["gg"] + tt["gr"]; nr_from_r = tt["rr"] + tt["rg"]
        P(f"  green->green {tt['gg']}  green->red (emergence) {tt['gr']}  P={tt['gr'] / max(nr_from_g, 1):.4f}")
        P(f"  red->red (persistence) {tt['rr']}  P={tt['rr'] / max(nr_from_r, 1):.4f}   red->green (dissipation) {tt['rg']}  P={tt['rg'] / max(nr_from_r, 1):.4f}")
    P("=== cross-check seg 2 @ 2025-06-11 14:11:15 (expect frac_severe~0.132, up_red=0, down_red=0, red 0.283..0.415) ===")
    P("  " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in cross.items()}))
    P(f"=== run time {time.time() - T0:.0f}s (reading {read_s:.0f}s) ===")
    open(os.path.join(out, "build_report.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    json.dump({"T": T, "N": N, "F": F, "transitions": {str(k): v for k, v in trans.items()},
               "base_rate": {str(k): int(v) for k, v in base_red.items()}, "n_masked": int(n_masked),
               "cross_check": cross}, open(os.path.join(out, "build_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
