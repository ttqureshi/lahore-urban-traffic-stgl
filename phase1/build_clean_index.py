"""Build the clean index (screenshot and segment flags) for the Lahore traffic dataset (Phase 1).

Reads (never modifies):
    output/traffic/timestamps.parquet
    output/traffic/traffic_<day>.parquet   (113 files, ~43.4 M rows, read one day at a time)
    output/graph/segments_static.parquet
Writes:
    output/clean/screenshot_flags.parquet  one row per screenshot (9,476)
    output/clean/segment_flags.parquet     one row per segment (4,577)

Rules
  * is_blank        = n_segments_observed < 1000
  * blank_uncertain = is_blank but the screenshot still shows a real amount of traffic
                      (n_segments_observed >= 100). These are kept usable and reported.
  * usable          = not is_blank, or blank_uncertain
  * is_heavy_failed = failed_tile_frac > 0.2 (informational only, never used to exclude)
  * observed_rate   = share of usable screenshots in which the segment has frac_observed >= 0.5
  * always_mask     = the 17 agreed segments (8 never in image / never seen, 9 seen in < 2 %
                      of usable screenshots). Other segments under 2 % are printed, not added.

"Flag" means flag: no traffic file is deleted or altered.
Run:  python phase1/build_clean_index.py
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAFFIC = os.path.join(ROOT, "output", "traffic")
GRAPH = os.path.join(ROOT, "output", "graph")
OUT = os.path.join(ROOT, "output", "clean")


def set_root(out_root):
    """--root: read and write another output folder (e.g. phase1/output2). Default: phase1/output."""
    global TRAFFIC, GRAPH, OUT
    TRAFFIC, GRAPH, OUT = (os.path.join(out_root, *p) for p in (("traffic",), ("graph",), ("clean",)))

BLANK_N = 1000
UNCERTAIN_N = 100
HEAVY_FAILED = 0.2
OBS = 0.5
RARE = 0.02
NEVER = [348, 2563, 3808, 3809, 3810, 3945, 3946, 3947]
RARELY = [349, 2562, 56, 2594, 3051, 3516, 2151, 3458, 3266]
N_SEG = 4577


def main():
    os.makedirs(OUT, exist_ok=True)
    ts = pd.read_parquet(os.path.join(TRAFFIC, "timestamps.parquet"))
    ts = ts.sort_values("timestamp").reset_index(drop=True)

    # one pass over the traffic: per-screenshot mean observed, per-segment observed counts
    shot_mean_obs = {}
    shot_n_obs = {}
    files = sorted(glob.glob(os.path.join(TRAFFIC, "traffic_*.parquet")))
    usable_pre = set(ts.timestamp[(ts.n_segments_observed >= BLANK_N)
                                  | (ts.n_segments_observed >= UNCERTAIN_N)])
    seen_count = np.zeros(N_SEG, dtype=np.int64)
    any_obs = np.zeros(N_SEG, dtype=bool)
    n_rows = 0
    for f in files:
        d = pd.read_parquet(f, columns=["timestamp", "seg_id", "frac_observed"])
        n_rows += len(d)
        d["timestamp"] = d["timestamp"].astype("datetime64[ns, Asia/Karachi]")
        g = d.groupby("timestamp").frac_observed
        shot_mean_obs.update(g.mean().to_dict())
        shot_n_obs.update(d[d.frac_observed >= OBS].groupby("timestamp").size().to_dict())
        u = d[d.timestamp.isin(usable_pre)]
        seen_count += np.bincount(u.seg_id[u.frac_observed >= OBS], minlength=N_SEG)
        any_obs |= np.bincount(u.seg_id[u.frac_observed > 0], minlength=N_SEG) > 0
        print(os.path.basename(f), len(d))
    print("traffic rows read:", n_rows)

    # ---- screenshot flags
    sf = ts[["timestamp", "file", "failed_tile_frac", "n_segments_observed"]].copy()
    sf.insert(1, "timestamp_utc", sf.timestamp.dt.tz_convert("UTC"))
    sf["mean_frac_observed"] = sf.timestamp.map(shot_mean_obs).astype("float64")
    recount = sf.timestamp.map(shot_n_obs).fillna(0).astype(int)
    assert (recount == sf.n_segments_observed).all(), "n_segments_observed does not match traffic"
    sf["is_blank"] = sf.n_segments_observed < BLANK_N
    sf["blank_uncertain"] = sf.is_blank & (sf.n_segments_observed >= UNCERTAIN_N)
    sf["is_heavy_failed"] = sf.failed_tile_frac > HEAVY_FAILED
    sf["usable"] = ~sf.is_blank | sf.blank_uncertain

    def blank_kind(r):
        if not r.is_blank:
            return "ok"
        if r.blank_uncertain:
            return "uncertain"
        return "failed_tiles" if r.failed_tile_frac >= 0.5 else "white_or_unloaded"
    sf["blank_type"] = sf.apply(blank_kind, axis=1)
    sf = sf[["timestamp", "timestamp_utc", "file", "failed_tile_frac", "n_segments_observed",
             "mean_frac_observed", "is_blank", "blank_uncertain", "blank_type",
             "is_heavy_failed", "usable"]]
    assert set(sf.timestamp[sf.usable]) == usable_pre
    sf.to_parquet(os.path.join(OUT, "screenshot_flags.parquet"), index=False)

    # ---- segment flags
    n_usable = int(sf.usable.sum())
    st = pd.read_parquet(os.path.join(GRAPH, "segments_static.parquet"))
    sg = pd.DataFrame(dict(seg_id=np.arange(N_SEG)))
    sg = sg.merge(st[["seg_id", "frac_in_image"]], on="seg_id", how="left")
    sg["n_usable_seen"] = seen_count
    sg["observed_rate"] = seen_count / n_usable
    sg["always_mask"] = sg.seg_id.isin(NEVER + RARELY)

    def reason(r):
        if r.seg_id in NEVER:
            return "never_in_image" if r.frac_in_image == 0 else "never_seen"
        if r.seg_id in RARELY:
            return "never_seen" if r.n_usable_seen == 0 else "rarely_seen"
        return "none"
    sg["mask_reason"] = sg.apply(reason, axis=1)
    sg.to_parquet(os.path.join(OUT, "segment_flags.parquet"), index=False)

    # ---- report
    b = sf[sf.is_blank]
    print(f"\nusable screenshots: {n_usable} of {len(sf)}")
    print("blank screenshots:", len(b), b.blank_type.value_counts().to_dict())
    print("blank max mean_frac_observed (excluding uncertain):",
          b[~b.blank_uncertain].mean_frac_observed.max())
    print("uncertain:\n", b[b.blank_uncertain].to_string())
    print("heavy failed:", int(sf.is_heavy_failed.sum()))
    rare = sg[sg.observed_rate < RARE]
    print("\nsegments under 2%:\n", rare.to_string())
    extra = rare[~rare.always_mask]
    missing = sg[sg.always_mask & (sg.observed_rate >= RARE)]
    print("under 2% but NOT in the list:", extra.seg_id.tolist())
    print("in the list but >= 2%:", missing.seg_id.tolist())
    print("never any observed>0 among usable:", np.where(~any_obs)[0].tolist())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="output folder to read/write (default phase1/output)")
    a = ap.parse_args()
    if a.root:
        set_root(os.path.abspath(a.root))
    main()
