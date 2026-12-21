"""Loading `phase1/output2/model_input/` and building forecasting windows.

Conventions (documented here because the report cites them)
----------------------------------------------------------
* A *time step* is one usable screenshot (~16 min apart, irregular).
* Anchor ``t`` = the last input step ("now"). Inputs are steps ``t-P+1 .. t``;
  targets are steps ``t+h`` for every ``h`` in ``horizons``.
* A window is valid only if all of ``t-P+1 .. t+max(h)`` lie in ONE contiguous
  run (``segment_id``) and inside ONE split range. Windows never cross a run
  boundary or a split boundary.
* Targets are NEVER filled. A target cell is used (loss or metric) only where
  ``mask[t+h, n] & isfinite(target) & node_keep[n]``.
* Inputs: NaN -> 0 after standardisation, and a per-feature "is finite" flag
  plus the ``mask`` channel are appended so the model can tell "0" from
  "unknown". This is the only place values are filled, and only on the input side.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

DEFAULT_FEATURES = [
    "frac_observed", "frac_free", "frac_moderate", "frac_heavy", "frac_severe",
    "cong_score", "red_share", "down_red", "up_red", "red_from_frac",
    "red_to_frac", "n_red_runs",
]


class ChunkedArray:
    """Read-only view over X_part_000.npy, X_part_001.npy, ... split along axis 0 (time).

    Supports what this package uses: X.shape/dtype, X[int], X[slice], X[int array],
    and X[first, rest...] (rest applied per part). Each part is memory-mapped.
    """

    def __init__(self, paths, mmap=True):
        self.parts = [np.load(p, mmap_mode="r" if mmap else None) for p in paths]
        lens = [len(p) for p in self.parts]
        self.offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.shape = (int(self.offsets[-1]),) + tuple(self.parts[0].shape[1:])
        self.dtype = self.parts[0].dtype
        self.ndim = len(self.shape)

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        a = np.concatenate([np.asarray(p) for p in self.parts])
        return a if dtype is None else a.astype(dtype)

    def __getitem__(self, key):
        first, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        T = self.shape[0]
        if isinstance(first, (int, np.integer)):
            i = int(first) % T
            k = int(np.searchsorted(self.offsets, i, "right") - 1)
            row = self.parts[k][i - self.offsets[k]]
            return row[rest] if rest else row
        if isinstance(first, slice) and (first.step in (None, 1)):
            a, b, _ = first.indices(T)
            out = []
            for k, p in enumerate(self.parts):
                lo, hi = max(a, self.offsets[k]), min(b, self.offsets[k + 1])
                if lo < hi:
                    sub = p[lo - self.offsets[k]:hi - self.offsets[k]]
                    out.append(np.asarray(sub[(slice(None),) + rest] if rest else sub))
            if not out:
                return np.asarray(self.parts[0][0:0][(slice(None),) + rest] if rest else self.parts[0][0:0])
            return np.concatenate(out)
        idx = np.arange(T)[first] if isinstance(first, slice) else np.asarray(first)
        shp = idx.shape
        flat = idx.ravel() % T
        ks = np.searchsorted(self.offsets, flat, "right") - 1
        out = None
        for k in np.unique(ks):
            sel = np.nonzero(ks == k)[0]
            sub = np.asarray(self.parts[k][flat[sel] - self.offsets[k]])
            if rest:
                sub = sub[(slice(None),) + rest]
            if out is None:
                out = np.empty((len(flat),) + sub.shape[1:], sub.dtype)
            out[sel] = sub
        if out is None:
            out = np.empty((0,) + self.shape[1:], self.dtype)
        return out.reshape(shp + out.shape[1:])


def load_X(data_dir, mmap=True):
    """X.npy if present, else the time chunks X_part_*.npy (Drive cannot hold one >1 GB file)."""
    import glob
    single = os.path.join(data_dir, "X.npy")
    if os.path.exists(single):
        return np.load(single, mmap_mode="r" if mmap else None)
    parts = sorted(glob.glob(os.path.join(data_dir, "X_part_*.npy")))
    if not parts:
        raise FileNotFoundError(f"neither X.npy nor X_part_*.npy in {data_dir}")
    ca = ChunkedArray(parts, mmap=mmap)
    return ca if mmap else np.asarray(ca)


def assemble_X(data_dir, out_path):
    """Concatenate X_part_*.npy into one X.npy (for a LOCAL disk, e.g. Colab /content)."""
    X = load_X(data_dir)
    if isinstance(X, np.ndarray) and os.path.abspath(getattr(X, "filename", "") or "") == os.path.abspath(out_path):
        return out_path
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=X.dtype, shape=X.shape)
    for t in range(0, X.shape[0], 500):
        out[t:t + 500] = X[t:t + 500]
    out.flush(); del out
    return out_path


def _load(path, mmap=False):
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def _parse_split(obj, T):
    """Accepts {"train":[s,e]} / {"train":{"start":s,"end":e}} / {"train":[i0,i1,...]}.

    Returns dict name -> (start, end_exclusive). If the ranges look inclusive
    (train.end + 1 == val.start), they are converted to exclusive ends.
    """
    if "splits" in obj and isinstance(obj["splits"], dict):
        obj = obj["splits"]
    alias = {"train": ["train", "tr"], "val": ["val", "valid", "validation"], "test": ["test", "te"]}
    out = {}
    for name, keys in alias.items():
        v = next((obj[k] for k in keys if k in obj), None)
        if v is None:
            raise KeyError(f"split.json has no '{name}' entry (keys: {list(obj)})")
        incl = False
        if isinstance(v, dict):
            if "t_end_exclusive" in v or "end_exclusive" in v:
                s = v.get("t_start", v.get("start"))
                e = v.get("t_end_exclusive", v.get("end_exclusive"))
            else:
                s = next(v[k] for k in ("t_start", "start", "lo", "from", "begin", "first") if k in v)
                e = next(v[k] for k in ("t_end", "end", "stop", "hi", "to", "last") if k in v)
                incl = bool(v.get("inclusive", v.get("end_inclusive", "last" in v or "t_end" in v)))
        elif isinstance(v, (list, tuple)) and len(v) == 2 and not isinstance(v[0], (list, tuple)):
            s, e = v
        elif isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], (list, tuple)):
            s, e = v[0]
        else:
            arr = np.asarray(v).ravel()
            s, e = int(arr.min()), int(arr.max()) + 1
        out[name] = [int(s), int(e) + (1 if incl else 0)]
    if out["train"][1] + 1 == out["val"][0] and out["val"][1] + 1 == out["test"][0]:
        for k in out:
            out[k][1] += 1
    for k in out:
        out[k][1] = min(out[k][1], T)
    return {k: tuple(v) for k, v in out.items()}


class ModelInput:
    """All arrays of `model_input/`. X and mask are memory-mapped unless in_memory."""

    def __init__(self, data_dir: str, in_memory: bool = False):
        self.dir = data_dir
        p = lambda f: os.path.join(data_dir, f)  # noqa: E731
        self.X = load_X(data_dir, mmap=not in_memory)              # (T,N,F) f16, NaN unknown
        self.mask = _load(p("mask.npy"), mmap=not in_memory).astype(bool, copy=False)  # (T,N)
        self.T, self.N, self.F = self.X.shape
        self.segment_id = _load(p("segment_id.npy")).astype(np.int64)
        self.gap_before_min = _load(p("gap_before_min.npy")).astype(np.float32)
        self.node_keep = (_load(p("node_keep.npy")).astype(bool) if os.path.exists(p("node_keep.npy"))
                          else np.ones(self.N, bool))
        self.static = _load(p("static.npy")).astype(np.float32) if os.path.exists(p("static.npy")) \
            else np.zeros((self.N, 0), np.float32)
        if self.static.ndim == 1:
            self.static = self.static[:, None]
        self.time_feats = _load(p("time_feats.npy")).astype(np.float32)
        if os.path.exists(p("weather.npy")):
            self.weather = _load(p("weather.npy"), mmap=not in_memory)  # (T,C,W)
            self.seg_to_cell = _load(p("seg_to_cell.npy")).astype(np.int64)
        else:
            self.weather = np.zeros((self.T, 1, 0), np.float32)
            self.seg_to_cell = np.zeros(self.N, np.int64)
        self.edge_index = _load(p("edge_index.npy")).astype(np.int64)
        self.edge_dist = (_load(p("edge_weight_dist_m.npy")).astype(np.float32)
                          if os.path.exists(p("edge_weight_dist_m.npy")) else None)
        with open(p("split.json")) as fh:
            self.split = _parse_split(json.load(fh), self.T)
        names = DEFAULT_FEATURES
        if os.path.exists(p("features.json")):
            with open(p("features.json")) as fh:
                fj = json.load(fh)
            names = fj.get("features", fj.get("X", fj)) if isinstance(fj, dict) else fj
            if isinstance(names, dict):
                names = names.get("names", DEFAULT_FEATURES)
            names = [n["name"] if isinstance(n, dict) else n for n in names]
            self.features_json = fj
        else:
            self.features_json = {}
        self.feature_names = list(names)
        self.i_cong = self.feature_names.index("cong_score")
        self.i_red = self.feature_names.index("red_share")
        assert len(self.segment_id) == self.T and self.mask.shape == (self.T, self.N)
        # contiguous-run index: changes whenever segment_id changes (robust even if ids repeat)
        self.run_index = np.concatenate([[0], np.cumsum(self.segment_id[1:] != self.segment_id[:-1])])

    # ------------------------------------------------------------------ time
    def time_info(self):
        """Returns (hour_float (T,), weekend bool (T,), source str), in Lahore local time."""
        if hasattr(self, "_time_info"):
            return self._time_info
        import pandas as pd
        ts = None
        for f in ("timestamps.npy", "timestamp.npy", "times.npy", "timestamp_utc.npy"):
            fp = os.path.join(self.dir, f)
            if os.path.exists(fp):
                arr = np.load(fp, allow_pickle=True)
                if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating):
                    a = float(np.nanmax(arr))
                    unit = "ns" if a > 1e17 else "us" if a > 1e14 else "ms" if a > 1e11 else "s"
                    ts = pd.to_datetime(arr, unit=unit, utc=True).tz_convert("Asia/Karachi")
                else:
                    ts = pd.to_datetime(arr)
                    ts = ts.tz_convert("Asia/Karachi") if ts.tz is not None else ts  # naive = local
                src = f
                break
        if ts is None:
            for f in ("timestamps.parquet", "timestamps.csv"):
                fp = os.path.join(self.dir, f)
                if os.path.exists(fp):
                    df = pd.read_parquet(fp) if f.endswith("parquet") else pd.read_csv(fp)
                    col = next(c for c in df.columns if "time" in c.lower())
                    ts = pd.to_datetime(df[col])
                    ts = ts.dt.tz_convert("Asia/Karachi") if ts.dt.tz is not None else ts
                    ts = pd.DatetimeIndex(ts)
                    src = f
                    break
        if ts is not None and len(ts) == self.T:
            hour = (ts.hour + ts.minute / 60.0).to_numpy(np.float32)
            weekend = np.isin(ts.dayofweek.to_numpy(), [5, 6])
            self._time_info = (hour, weekend, src)
            return self._time_info
        # fallback: decode time_feats. Names from features.json["time_feats"] if present.
        tf = self.time_feats
        names = None
        if isinstance(self.features_json, dict):
            names = self.features_json.get("time_feats") or self.features_json.get("time_features")
        names = [str(n).lower() for n in names] if names else None

        def col(*keys):
            if names is None:
                return None
            for i, n in enumerate(names):
                if all(k in n for k in keys):
                    return i
            return None
        binary = [i for i in range(tf.shape[1]) if np.isin(np.unique(tf[:, i]), [0, 1]).all()]
        i_ts, i_tc = col("tod", "sin") or col("hour", "sin"), col("tod", "cos") or col("hour", "cos")
        if i_ts is None or i_tc is None:
            nb = [i for i in range(tf.shape[1]) if i not in binary]
            i_ts, i_tc = nb[0], nb[1]
        hour = (np.arctan2(tf[:, i_ts], tf[:, i_tc]) % (2 * np.pi)) / (2 * np.pi) * 24
        i_we = col("weekend")
        if i_we is None and binary:
            i_we = binary[0]
        if i_we is not None:
            weekend = tf[:, i_we] > 0.5
            src = f"time_feats(tod cols {i_ts},{i_tc}; weekend col {i_we})"
        else:
            rest = [i for i in range(tf.shape[1]) if i not in (i_ts, i_tc)]
            dow = np.round((np.arctan2(tf[:, rest[0]], tf[:, rest[1]]) % (2 * np.pi)) / (2 * np.pi) * 7) % 7
            weekend = np.isin(dow, [5, 6])
            src = f"time_feats(tod cols {i_ts},{i_tc}; dow cols {rest[:2]}, 0=Mon assumed)"
        self._time_info = (hour.astype(np.float32), weekend, src)
        return self._time_info

    # --------------------------------------------------------------- windows
    def anchors(self, split: str, P: int, horizons, every: int = 1):
        s, e = self.split[split]
        return valid_anchors(self.run_index, s, e, P, max(horizons), every)

    def road_type(self, segments_path: str | None = None):
        """(N,) array of road_type strings, or None (respects a node subset)."""
        rt = self._road_type(segments_path)
        if rt is not None and len(rt) != self.N and hasattr(self, "node_ids"):
            rt = rt[self.node_ids]
        return rt if rt is None or len(rt) == self.N else None

    def _road_type(self, segments_path=None):
        """Looks in model_input (road_type.npy, static one-hots), then segments.parquet."""
        for f in ("road_type.npy",):
            fp = os.path.join(self.dir, f)
            if os.path.exists(fp):
                return np.load(fp, allow_pickle=True).astype(str)
        sf = os.path.join(self.dir, "static_features.json")
        if os.path.exists(sf):                       # one-hot road_type_* columns of static.npy
            with open(sf) as fh:
                sn = json.load(fh).get("names", [])
            cols = [i for i, n in enumerate(sn) if n.startswith("road_type_")]
            if cols and len(sn) == self.static.shape[1]:
                oh = self.static[:, cols]
                if np.allclose(oh.sum(1), 1):
                    return np.array([sn[c][len("road_type_"):] for c in cols])[oh.argmax(1)]
        cands = [segments_path] if segments_path else []
        cands += [os.path.join(self.dir, "segments.parquet"),
                  os.path.join(self.dir, "..", "graph", "segments.parquet")]
        for fp in cands:
            if fp and os.path.exists(fp):
                import pandas as pd
                df = pd.read_parquet(fp, columns=["seg_id", "road_type"]).set_index("seg_id")
                if len(df) >= self.N:
                    return df.loc[np.arange(len(df)), "road_type"].astype(str).to_numpy()
        return None


def valid_anchors(run_index, start, end, P, max_h, every=1):
    """Anchors t with t-P+1 >= start, t+max_h < end, and all steps in one contiguous run."""
    run_index = np.asarray(run_index)
    lo, hi = start + P - 1, end - 1 - max_h
    if hi < lo:
        return np.zeros(0, np.int64)
    t = np.arange(lo, hi + 1, dtype=np.int64)
    ok = run_index[t - P + 1] == run_index[t + max_h]  # run_index is monotone, so equal ends => same run
    return t[ok][::every]


# ----------------------------------------------------------------- normalisation
@dataclass
class Norm:
    x_mu: np.ndarray
    x_sd: np.ndarray
    w_mu: np.ndarray
    w_sd: np.ndarray
    s_mu: np.ndarray
    s_sd: np.ndarray
    gap_mu: float
    gap_sd: float
    node_cong: np.ndarray   # per-node train mean of cong_score (fallback when nothing observed)
    node_red: np.ndarray    # per-node train mean of red_share

    def to_json(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}

    @staticmethod
    def from_json(d):
        return Norm(**{k: (np.asarray(v, np.float32) if isinstance(v, list) else v) for k, v in d.items()})


def compute_norm(mi: ModelInput, max_steps: int = 600, seed: int = 0) -> Norm:
    """Statistics from the TRAIN range only (a random sample of steps for memory)."""
    s, e = mi.split["train"]
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.choice(np.arange(s, e), size=min(max_steps, e - s), replace=False))
    sums = np.zeros(mi.F); sq = np.zeros(mi.F); cnt = np.zeros(mi.F)
    nc_sum = np.zeros(mi.N); nr_sum = np.zeros(mi.N); n_cnt = np.zeros(mi.N); nr_cnt = np.zeros(mi.N)
    for i in range(0, len(steps), 50):
        idx = steps[i:i + 50]
        x = np.asarray(mi.X[idx], dtype=np.float64)           # (k,N,F)
        fin = np.isfinite(x)
        xz = np.where(fin, x, 0.0)
        sums += xz.sum((0, 1)); sq += (xz ** 2).sum((0, 1)); cnt += fin.sum((0, 1))
        m = np.asarray(mi.mask[idx])
        c, r = x[..., mi.i_cong], x[..., mi.i_red]
        vc, vr = m & np.isfinite(c), m & np.isfinite(r)
        nc_sum += np.where(vc, c, 0).sum(0); n_cnt += vc.sum(0)
        nr_sum += np.where(vr, r, 0).sum(0); nr_cnt += vr.sum(0)
    mu = sums / np.maximum(cnt, 1)
    sd = np.sqrt(np.maximum(sq / np.maximum(cnt, 1) - mu ** 2, 0))
    sd[sd < 1e-6] = 1.0
    gc = nc_sum.sum() / max(n_cnt.sum(), 1); gr = nr_sum.sum() / max(nr_cnt.sum(), 1)
    node_cong = np.where(n_cnt > 0, nc_sum / np.maximum(n_cnt, 1), gc)
    node_red = np.where(nr_cnt > 0, nr_sum / np.maximum(nr_cnt, 1), gr)
    W = mi.weather.shape[-1]
    if W:
        w = np.asarray(mi.weather[steps], dtype=np.float64).reshape(-1, W)
        w_mu = np.nanmean(w, 0); w_sd = np.nanstd(w, 0)
        w_mu = np.nan_to_num(w_mu); w_sd = np.where(np.isfinite(w_sd) & (w_sd > 1e-6), w_sd, 1.0)
    else:
        w_mu = np.zeros(0); w_sd = np.ones(0)
    st = mi.static.astype(np.float64)
    if st.shape[1]:
        s_mu = np.nan_to_num(np.nanmean(st, 0)); s_sd = np.nanstd(st, 0)
        s_sd = np.where(np.isfinite(s_sd) & (s_sd > 1e-6), s_sd, 1.0)
    else:
        s_mu = np.zeros(0); s_sd = np.ones(0)
    g = np.log1p(np.clip(mi.gap_before_min[s:e], 0, None))
    g = g[np.isfinite(g)]
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    return Norm(f32(mu), f32(sd), f32(w_mu), f32(w_sd), f32(s_mu), f32(s_sd),
                float(g.mean()) if len(g) else 0.0, float(g.std() + 1e-6) if len(g) else 1.0,
                f32(node_cong), f32(node_red))


# ------------------------------------------------------------------- dataset
class WindowDataset(torch.utils.data.Dataset):
    """One item = one anchor. Returns RAW arrays (NaNs kept); features are built on device."""

    def __init__(self, mi: ModelInput, anchors, P: int, horizons):
        self.mi, self.anchors, self.P = mi, np.asarray(anchors, np.int64), P
        self.h = np.asarray(horizons, np.int64)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        mi, t, P = self.mi, int(self.anchors[i]), self.P
        sl = slice(t - P + 1, t + 1)
        ti = t + self.h
        y = np.asarray(mi.X[ti][:, :, [mi.i_cong, mi.i_red]], dtype=np.float32)  # (H,N,2), NaN kept
        return {
            "anchor": t,
            "x": torch.from_numpy(np.array(mi.X[sl], dtype=np.float16)),        # (P,N,F)
            "m": torch.from_numpy(np.array(mi.mask[sl], dtype=bool)),           # (P,N)
            "tf": torch.from_numpy(np.asarray(mi.time_feats[sl], dtype=np.float32)),
            "w": torch.from_numpy(np.asarray(mi.weather[sl], dtype=np.float32)),  # (P,C,W)
            "gap": torch.from_numpy(np.asarray(mi.gap_before_min[sl], dtype=np.float32)),
            "y_cong": torch.from_numpy(y[..., 0]),                                # (H,N)
            "y_red": torch.from_numpy(y[..., 1]),
            "y_mask": torch.from_numpy(np.asarray(mi.mask[ti], dtype=bool)),      # (H,N)
            "now_red": torch.from_numpy(np.asarray(mi.X[t, :, mi.i_red], dtype=np.float32)),
            "now_mask": torch.from_numpy(np.asarray(mi.mask[t], dtype=bool)),
        }


def make_loader(mi, anchors, P, horizons, batch_size, shuffle_seed=None, num_workers=0):
    ds = WindowDataset(mi, anchors, P, horizons)
    order = np.arange(len(ds))
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(len(ds))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, sampler=order.tolist(),
                                       num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                                       persistent_workers=False)


class FeatureBuilder(torch.nn.Module):
    """Turns a raw batch into model input (B,P,N,C) and target-validity masks, on device."""

    def __init__(self, mi: ModelInput, norm: Norm, drop_feats=(), use_weather=True):
        super().__init__()
        keep = [i for i in range(mi.F) if i not in set(drop_feats)]
        self.register_buffer("feat_idx", torch.as_tensor(keep, dtype=torch.long))
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32))  # noqa: E731
        self.register_buffer("x_mu", t(norm.x_mu)); self.register_buffer("x_sd", t(norm.x_sd))
        self.register_buffer("w_mu", t(norm.w_mu)); self.register_buffer("w_sd", t(norm.w_sd))
        st = (mi.static - norm.s_mu) / norm.s_sd
        self.register_buffer("static", t(np.nan_to_num(st)))
        self.register_buffer("seg_to_cell", torch.as_tensor(mi.seg_to_cell, dtype=torch.long))
        self.register_buffer("node_keep", torch.as_tensor(mi.node_keep, dtype=torch.bool))
        self.register_buffer("node_cong", t(norm.node_cong)); self.register_buffer("node_red", t(norm.node_red))
        self.gap_mu, self.gap_sd = norm.gap_mu, norm.gap_sd
        self.i_cong, self.i_red = mi.i_cong, mi.i_red
        self.F, self.S = len(keep), mi.static.shape[1]
        self.W = mi.weather.shape[-1] if use_weather else 0     # --no_weather: drop weather channels only
        self.n_tf = mi.time_feats.shape[1]
        self.in_dim = 2 * self.F + 1 + self.n_tf + self.W + 1 + self.S

    def inputs(self, b):
        x = b["x"].float().index_select(-1, self.feat_idx)  # (B,P,N,F_used)
        B, P, N, F = x.shape
        fin = torch.isfinite(x)
        mu, sd = self.x_mu[self.feat_idx], self.x_sd[self.feat_idx]
        xn = torch.where(fin, (x - mu) / sd, torch.zeros_like(x))  # INPUT-side fill only
        parts = [xn, fin.float(), b["m"].float().unsqueeze(-1),
                 b["tf"].float()[:, :, None, :].expand(B, P, N, self.n_tf)]
        if self.W:
            w = (b["w"].float() - self.w_mu) / self.w_sd
            w = torch.nan_to_num(w)[:, :, self.seg_to_cell, :]   # (B,P,N,W)
            parts.append(w)
        g = (torch.log1p(b["gap"].float().clamp_min(0)) - self.gap_mu) / self.gap_sd
        parts.append(torch.nan_to_num(g)[:, :, None, None].expand(B, P, N, 1))
        if self.S:
            parts.append(self.static[None, None].expand(B, P, N, self.S))
        return torch.cat(parts, -1)

    def last_observed(self, b):
        """Last valid cong_score / red_share inside the input window, else per-node train mean."""
        x = b["x"].float()
        out = []
        for idx, fb in ((self.i_cong, self.node_cong), (self.i_red, self.node_red)):
            v = x[..., idx]                                   # (B,P,N)
            ok = b["m"] & torch.isfinite(v)
            P = v.shape[1]
            pos = torch.arange(P, device=v.device).view(1, P, 1).expand_as(v)
            last = torch.where(ok, pos, torch.full_like(pos, -1)).max(1).values  # (B,N)
            has = last >= 0
            val = torch.gather(torch.nan_to_num(v), 1, last.clamp_min(0).unsqueeze(1)).squeeze(1)
            out.append(torch.where(has, val, fb.expand_as(val)))
            out.append(has)
        return out  # cong, has_cong, red, has_red

    def targets(self, b, thresh):
        """Validity masks for targets. Values themselves are never filled."""
        keep = self.node_keep.view(1, 1, -1)
        vr = b["y_mask"] & torch.isfinite(b["y_cong"]) & keep
        vc = b["y_mask"] & torch.isfinite(b["y_red"]) & keep
        lab = (b["y_red"] >= thresh).float()   # meaningless where vc is False; never used there
        return vr, vc, lab
