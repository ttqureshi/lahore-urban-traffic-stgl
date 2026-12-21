"""
extract_runs.py — Phase 1, step 2b: WHERE along each road segment each colour was, per screenshot.

extract_traffic.py collapses the colour of every segment into four length shares (frac_observed, frac_moderate,
frac_heavy, frac_severe) and throws the positions away. This script reads the screenshot in exactly the same way
(it imports Static and line_levels from extract_traffic.py, so colour rules, thresholds and cleaning are the very
same code) and keeps the positions: one row per RUN, i.e. per stretch of a segment with one colour level.

    timestamp   same convention as the traffic parquets (Lahore local time, tz Asia/Karachi)
    seg_id      int32
    run         int16    0, 1, 2, ... in the segment's direction of travel
    from_m      float32  metres from the segment's start (travel direction) where the run begins
    to_m        float32  metres from the segment's start where the run ends
    from_frac   float32  from_m / segment length (0-1)
    to_frac     float32  to_m / segment length (0-1)
    level       int8     0 unknown, 1 free (green), 2 moderate (orange), 3 heavy (red), 4 severe (dark red)

The runs of one segment tile 0 -> segment length with no gap and no overlap; neighbouring runs always have
different levels (equal levels are merged, also across the OSM pieces a segment is made of).

Direction / order (worked out from extract_traffic.Static and build_graph.py, checked by --geometry):
  * segment_parts.parquet lists the pieces of a segment in driving order (`part` 0, 1, ...), and frac_from /
    frac_to are measured along the OSM piece u -> v, which is the driving direction of that directed piece;
  * Static maps a piece onto its drawing line: samples i0..i1 (from frac_from/frac_to). The line is drawn a -> b;
    a piece that drives b -> a has `reverse=True` and reads it backwards (local = n - 1 - local). After that
    step the samples of every piece are already in its driving order;
  * so the segment = its pieces sorted by `part`, each piece's samples in the order Static built them;
  * each sample of a piece stands for an equal share of the piece's length (length_m / n_samples), the same
    weight Static uses for the shares. That is why the shares rebuilt from the runs equal frac_* exactly.

One pass per screenshot writes BOTH the shares (exactly as extract_traffic.py: same code, same values) and the runs.

Usage (from the project folder; --root defaults to phase1/output2, which must contain graph/):
    python phase1/extract_runs.py D:/Lahore/Images/PNG/2025-06-11/2025-06-11_14-11-15.png --check
                       # compare with phase1/output2/_reference/traffic (or --ref DIR); writes nothing
    python phase1/extract_runs.py <images or folders> [--root DIR]      # write per-image files + day files
    python phase1/extract_runs.py --geometry          # check the driving order against the map geometry
    python phase1/extract_runs.py --synthetic         # run-building test on made-up level arrays (no image needed)
For the whole archive use:  python phase1/build_all.py D:/Lahore/Images/PNG --workers 2
(= run_full.py --what both --out phase1/output2, then the downstream tables and the self-check)

Outputs (never inside phase1/output/)
    <root>/traffic/<date>/<image>.parquet          shares, one row per segment (as before)
    <root>/traffic_runs/<date>/<image>.parquet     runs (zstd); image info incl. n_runs, max_check_error in metadata
    <root>/traffic_runs/runs_<date>.parquet        all images of the day
"""
import os, sys, json, time, glob, argparse
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_traffic as et

# Output root: phase1/output2 (the canonical dataset). One pass per image writes BOTH
#   <root>/traffic/<day>/<image>.parquet        the shares, exactly as extract_traffic.py (same schema, same values)
#   <root>/traffic_runs/<day>/<image>.parquet   the runs
# Static tables (graph, alignment) are read from <root>/graph, never from phase1/output.
# Names run_full.py expects of an extraction module: TRAFFIC (per-image share files, logs), GRAPH, ROOT, TZ,
# out_path, is_done, _worker, save_image, combine_extra, extra_dirs, configure.
DEFAULT_ROOT = os.path.join(HERE, "output2")
OLD_ROOT = os.path.join(HERE, "output")             # never written by this module
TRAFFIC = os.path.join(DEFAULT_ROOT, "traffic")
RUNS = os.path.join(DEFAULT_ROOT, "traffic_runs")
GRAPH = os.path.join(DEFAULT_ROOT, "graph")
ROOT, TZ = et.ROOT, et.TZ
COMBINED_PREFIX = "traffic"                          # run_full writes traffic_<day>; combine_extra writes runs_<day>
STATIC_NEEDED = ["lines_static.parquet", "edges_static.parquet", "segment_parts.parquet", "segments.parquet",
                 "alignment.json"]


def configure():
    """Derive all folders from TRAFFIC (= <root>/traffic) and point extract_traffic / pixels at <root>/graph.
    Called in the main process and in every worker before anything is read."""
    global RUNS, GRAPH
    root = os.path.dirname(os.path.abspath(TRAFFIC))
    if os.path.abspath(root) == os.path.abspath(OLD_ROOT):
        raise RuntimeError("extract_runs never writes into phase1/output; use phase1/output2 (or a scratch folder)")
    RUNS = os.path.join(root, "traffic_runs")
    GRAPH = os.path.join(root, "graph")
    missing = [f for f in STATIC_NEEDED if not os.path.exists(os.path.join(GRAPH, f))]
    if missing:   # never let extract_traffic.Static() fall back to rebuilding the static lines
        raise RuntimeError(f"frozen graph files missing in {GRAPH}: {missing} (copy phase1/output/graph there)")
    et.GRAPH = GRAPH
    os.environ["LAHORE_GRAPH_DIR"] = GRAPH           # pixels.load_transform reads alignment.json from here
    return root
LEVEL_NAMES = {0: "unknown", 1: "free", 2: "moderate", 3: "heavy", 4: "severe"}
CHECK_TOL = 1e-4


class Layout:
    """Static order of all samples of all segments, in driving order, with their metre positions. Built once."""
    def __init__(self, S):
        self.S = S
        starts = np.r_[0, np.cumsum(S.part_n)]
        parts = S.parts
        assert len(parts) == len(S.part_n)
        order = np.lexsort((parts.part.values, parts.seg_id.values))          # by segment, then part number
        perm = np.concatenate([np.arange(starts[r], starts[r + 1]) for r in order])
        self.idx = S.part_idx[perm]                     # global line-sample index, driving order
        self.seg = S.part_seg[perm].astype(np.int64)
        w = S.part_w[perm].astype(np.float64)
        assert (np.diff(self.seg) >= 0).all()
        first = np.r_[True, self.seg[1:] != self.seg[:-1]]
        assert first.sum() == S.n_seg and np.array_equal(self.seg[first], np.arange(S.n_seg)), \
            "every segment must have at least one sample"
        cs = np.cumsum(w)
        base = (cs - w)[first][self.seg]                # cumulative metres before this segment
        self.pos0 = cs - w - base                       # metres from segment start where the sample's cell begins
        self.pos1 = cs - base                           # ... and ends
        self.seg_len = S.seg_len                        # = sum of the parts' length_m (segments.length_m, unrounded)
        # the last cell of a segment ends exactly at its length (removes float drift of the cumulative sum)
        last = np.r_[self.seg[1:] != self.seg[:-1], True]
        self.pos1[last] = self.seg_len[self.seg[last]]

    def runs(self, levels, ts):
        """levels: per line sample (as line_levels returns) -> runs DataFrame."""
        lv = levels[self.idx].astype(np.int8)
        return self.runs_from_sample_levels(lv, ts)

    def runs_from_sample_levels(self, lv, ts):
        seg = self.seg
        brk = np.r_[True, (seg[1:] != seg[:-1]) | (lv[1:] != lv[:-1])]
        st = np.flatnonzero(brk)
        en = np.r_[st[1:], len(lv)] - 1
        rseg = seg[st]
        newseg = np.r_[True, rseg[1:] != rseg[:-1]]
        run = np.arange(len(st)) - np.maximum.accumulate(np.where(newseg, np.arange(len(st)), 0))
        f, t = self.pos0[st], self.pos1[en]
        L = self.seg_len[rseg]
        return pd.DataFrame(dict(timestamp=ts, seg_id=rseg.astype(np.int32), run=run.astype(np.int16),
                                 from_m=f.astype(np.float32), to_m=t.astype(np.float32),
                                 from_frac=(f / L).astype(np.float32), to_frac=(t / L).astype(np.float32),
                                 level=lv[st].astype(np.int8))) \
                 .astype({"timestamp": f"datetime64[ms, {TZ}]"})          # as stored in the traffic parquets


def shares_from_runs(runs, n_seg, seg_len=None):
    """Length-weighted shares per segment, rebuilt from runs (the self-check). Uses from_m/to_m as stored."""
    d = (runs.to_m.astype(np.float64) - runs.from_m.astype(np.float64)).values
    s = runs.seg_id.values
    L = np.bincount(s, weights=d, minlength=n_seg) if seg_len is None else seg_len
    out = {}
    for name, mask in [("frac_observed", runs.level.values > 0), ("frac_moderate", runs.level.values == 2),
                       ("frac_heavy", runs.level.values == 3), ("frac_severe", runs.level.values == 4)]:
        out[name] = np.bincount(s, weights=d * mask, minlength=n_seg) / L
    return pd.DataFrame(out)


def validate(runs, lay):
    """Structure checks: tiling 0 -> length with no gaps, run numbers, no equal neighbours."""
    S = lay.S
    r = runs
    assert r.seg_id.nunique() == S.n_seg, "some segment has no run"
    same = r.seg_id.values[1:] == r.seg_id.values[:-1]
    assert (r.run.values[1:][same] == r.run.values[:-1][same] + 1).all() and (r.run.values[1:][~same] == 0).all()
    assert r.run.values[0] == 0
    assert np.array_equal(r.from_m.values[1:][same], r.to_m.values[:-1][same]), "gap/overlap between runs"
    assert (r.level.values[1:][same] != r.level.values[:-1][same]).all(), "unmerged neighbours"
    assert (r.to_m.values > r.from_m.values).all()
    firsts = r[r.run == 0]
    assert (firsts.from_m == 0).all()
    lasts = r.groupby("seg_id").to_m.last().values.astype(np.float64)
    assert np.abs(lasts - S.seg_len).max() < 1e-3, "last run does not end at the segment length"
    return True


def extract_image_both(path, S, lay):
    """One screenshot, read ONCE -> (shares DataFrame exactly as extract_traffic.extract_image, its image info,
    runs DataFrame, runs image info)."""
    import cv2
    t0 = time.time()
    img = cv2.imread(path)
    assert img is not None, f"cannot read {path}"
    levels, failed_frac = et.line_levels(img, S)
    del img
    # ---- the shares: the same lines as extract_traffic.extract_image (same values, same dtypes)
    lv = levels[S.part_idx]
    def share(mask):
        return (np.bincount(S.part_seg, weights=S.part_w * mask, minlength=S.n_seg) / S.seg_len).astype(np.float32)
    ts = et.image_time(path)
    df = pd.DataFrame(dict(timestamp=ts, seg_id=np.arange(S.n_seg, dtype=np.int32),
                           frac_observed=share(lv > 0), frac_moderate=share(lv == 2),
                           frac_heavy=share(lv == 3), frac_severe=share(lv == 4)))
    # ---- the runs, from the same levels
    runs = lay.runs(levels, ts)
    info = dict(file=os.path.basename(path), timestamp=ts, failed_tile_frac=round(failed_frac, 4),
                n_segments_observed=int((df.frac_observed >= 0.5).sum()),
                seconds=round(time.time() - t0, 1))
    rinfo = dict(info, n_runs=len(runs))
    return df, info, runs, rinfo


FRAC = ["frac_observed", "frac_moderate", "frac_heavy", "frac_severe"]


def self_check(runs, df, lay):
    """HARD check: shares rebuilt from the runs must equal the frac_* shares (max abs error), plus structure."""
    validate(runs, lay)
    rs = shares_from_runs(runs, lay.S.n_seg, lay.seg_len)
    err = float(np.abs(rs.values - df[FRAC].values.astype(np.float64)).max())
    if err > CHECK_TOL:
        raise AssertionError(f"runs do not reproduce the frac_* shares: max error {err:.2e} > {CHECK_TOL}")
    return err


# ------------------------------------------------------------------ files
def out_path(path):
    """per-image shares file (run_full.py's name)"""
    stem = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(TRAFFIC, stem[:10], stem + ".parquet")


def runs_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(RUNS, stem[:10], stem + ".parquet")


def is_done(path):
    """resume only when BOTH outputs of the image exist"""
    return os.path.exists(out_path(path)) and os.path.exists(runs_path(path))


def save_image(df, info, path, compression="snappy"):
    """per-image parquet with image-level info as metadata; atomic (tmp + rename)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"image_info"] = json.dumps({k: str(v) for k, v in info.items()}).encode()
    tmp = path + ".tmp"
    pq.write_table(table.replace_schema_metadata(meta), tmp, compression=compression)
    os.replace(tmp, path)


_S = _L = None
def _static():
    global _S, _L
    if _S is None:
        configure()
        _S = et.Static()
        _L = Layout(_S)
    return _S, _L


def _worker(path):
    S, lay = _static()
    out, rout = out_path(path), runs_path(path)
    if os.path.exists(out) and os.path.exists(rout):
        return out, None
    df, info, runs, rinfo = extract_image_both(path, S, lay)
    rinfo["max_check_error"] = f"{self_check(runs, df, lay):.2e}"        # raises (image = ERROR) if it fails
    # runs first, shares last: the shares file is what marks an image as started-and-finished for old tools;
    # resume needs both, so a kill between the two writes just redoes the image
    _save_atomic(runs, rinfo, rout, "zstd")
    save_image(df, info, out)                                              # run_full swaps in its atomic writer
    import psutil
    info["peak_mem_gb"] = round(psutil.Process().memory_info().peak_wset / 1e9, 2) if os.name == "nt" else None
    print(f"  {info['file']}: {info['seconds']} s, {rinfo['n_runs']} runs, check error {rinfo['max_check_error']}, "
          f"peak {info['peak_mem_gb']} GB", flush=True)
    return out, info


_save_atomic = save_image                       # keeps the runs writer even when run_full replaces save_image


def combine_extra(day):
    """runs_<day>.parquet from the per-image runs files (run_full calls this after traffic_<day>.parquet)"""
    files = sorted(glob.glob(os.path.join(RUNS, day, "*.parquet")))
    if files:
        out = os.path.join(RUNS, f"runs_{day}.parquet")
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) \
          .to_parquet(out + ".tmp", index=False, compression="zstd")
        os.replace(out + ".tmp", out)


def extra_dirs():
    return [RUNS]


def extra_day_files(day):
    return [os.path.join(RUNS, f"runs_{day}.parquet")]


# ------------------------------------------------------------------ checks without writing anything
def compare_with_traffic(path, S, lay, show_seg=(2,), ref_dir=None):
    """Extract one image and compare with a stored reference shares file (read only)."""
    df, info, runs, rinfo = extract_image_both(path, S, lay)
    err_internal = self_check(runs, df, lay)
    stem = os.path.splitext(os.path.basename(path))[0]
    ref_dir = ref_dir or os.path.join(DEFAULT_ROOT, "_reference", "traffic")
    tr_path = os.path.join(ref_dir, stem[:10], stem + ".parquet")
    print(f"\n{info['file']}: {len(runs)} runs ({len(runs) / S.n_seg:.2f} per segment), {info['seconds']} s")
    print(f"  self-check runs vs shares: max error {err_internal:.2e}")
    e = None
    if os.path.exists(tr_path):
        tr = pd.read_parquet(tr_path).sort_values("seg_id").reset_index(drop=True)
        assert (tr.timestamp == runs.timestamp.iloc[0]).all(), "timestamp convention differs"
        same = all(np.array_equal(df[c].values, tr[c].values) for c in ["seg_id"] + FRAC)
        rs = shares_from_runs(runs, S.n_seg, lay.seg_len)
        e = np.abs(rs[FRAC].values - tr[FRAC].values.astype(np.float64))
        print(f"  shares identical to reference {tr_path}: {same}")
        print(f"  runs vs reference shares: max error {e.max():.2e} "
              f"(per column: {', '.join(f'{c[5:]} {x:.1e}' for c, x in zip(FRAC, e.max(0)))}); "
              f"segments off by > {CHECK_TOL}: {int((e.max(1) > CHECK_TOL).sum())}")
    else:
        print(f"  (no reference shares file at {tr_path})")
    for s in show_seg:
        print(f"  segment {s} (length {lay.seg_len[s]:.1f} m):")
        print(runs[runs.seg_id == s].to_string(index=False))
    return runs, err_internal, (None if e is None else float(e.max()))


def geometry_check(S, lay):
    """Is the sample order really the driving order? Compare with the segment geometry in segments.parquet
    (its coordinates run start -> end, built by build_graph.py from the pieces in order)."""
    from shapely import wkt
    import pixels as px
    T = px.load_transform()
    allxy = np.vstack([xy for xy, _ in S.samples])
    xy = allxy[lay.idx]
    seg = lay.seg
    first = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    last = np.r_[first[1:], len(seg)] - 1
    segs = pd.read_parquet(os.path.join(GRAPH, "segments.parquet"), columns=["seg_id", "geometry_wkt", "length_m"])
    ends = np.array([px.lonlat_to_px(np.array(wkt.loads(g).coords)[[0, -1]], T) for g in segs.geometry_wkt])
    a, b = xy[first], xy[last]
    ok_d = np.linalg.norm(a - ends[:, 0], axis=1) + np.linalg.norm(b - ends[:, 1], axis=1)
    bad_d = np.linalg.norm(a - ends[:, 1], axis=1) + np.linalg.norm(b - ends[:, 0], axis=1)
    m_px = S.m_px
    long_ = segs.length_m.values > 10 * m_px            # ignore tiny segments (start ~ end)
    print(f"start/end test on {long_.sum()} segments longer than 10 px: driving order right for "
          f"{int((ok_d < bad_d)[long_].sum())}, reversed for {int((ok_d > bad_d)[long_].sum())}, undecided "
          f"(start = end, loops/roundabouts) {int((ok_d == bad_d)[long_].sum())}; median distance of first "
          f"sample to segment start {np.median(np.linalg.norm(a - ends[:, 0], axis=1)):.1f} px")
    # quarter-point test (also decides loops): the sample 25% along the segment must lie near the geometry's
    # 25% point, not its 75% point
    geoms = [wkt.loads(g) for g in segs.geometry_wkt]
    q = np.array([px.lonlat_to_px(np.array([g.interpolate(f, normalized=True).coords[0] for f in (0.25, 0.75)]), T)
                  for g in geoms])
    rel = lay.pos0 / lay.seg_len[seg]
    iq = np.array([first[s] + np.searchsorted(rel[first[s]:last[s] + 1], 0.25) for s in range(S.n_seg)])
    iq = np.minimum(iq, last)
    d25, d75 = np.linalg.norm(xy[iq] - q[:, 0], axis=1), np.linalg.norm(xy[iq] - q[:, 1], axis=1)
    apart = long_ & (np.linalg.norm(q[:, 0] - q[:, 1], axis=1) > 10)     # hairpins: 25% and 75% points coincide
    print(f"quarter-point test on {apart.sum()} segments whose 25% and 75% points are > 10 px apart: right "
          f"{int((d25 < d75)[apart].sum())}, reversed {int((d25 >= d75)[apart].sum())}; median distance to the "
          f"25% point {np.median(d25[apart]):.1f} px")
    # inside a segment, consecutive samples are ~1 px apart; a jump means pieces joined in the wrong order
    same = seg[1:] == seg[:-1]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)[same]
    print(f"step between consecutive samples inside a segment: median {np.median(step):.2f} px, "
          f"99.9% {np.quantile(step, 0.999):.1f} px, max {step.max():.1f} px")
    # consecutive segments of the graph: end of src should be close to start of dst
    adj = pd.read_parquet(os.path.join(GRAPH, "adjacency.parquet"))
    gap = np.linalg.norm(b[adj.src.values] - a[adj.dst.values], axis=1)
    gap_rev = np.linalg.norm(a[adj.src.values] - b[adj.dst.values], axis=1)
    gap_geo = np.linalg.norm(ends[adj.src.values, 1] - ends[adj.dst.values, 0], axis=1)
    print(f"graph connections ({len(adj)}): end of src -> start of dst median {np.median(gap):.1f} px "
          f"(if the order were reversed: median {np.median(gap_rev):.1f} px); the same gap measured on the "
          f"segment geometry: median {np.median(gap_geo):.1f} px. (Large gaps on some connections are a graph "
          f"property: a connection can pass through a junction inside a segment.)")
    return int((d25 >= d75)[apart].sum())


def synthetic_test(S, lay, seed=0):
    """Feed made-up level arrays through the same mapping code (no screenshot needed)."""
    rng = np.random.default_rng(seed)
    n = S.offset[-1]
    for k in range(3):
        levels = np.repeat(rng.integers(0, 5, n // 40 + 1), 40)[:n].astype(np.uint8)   # blocky, like real runs
        levels[rng.random(n) < 0.01] = rng.integers(0, 5)
        runs = lay.runs(levels, pd.Timestamp("2025-06-11 00:00:00").tz_localize(TZ))
        lv = levels[S.part_idx]
        def share(mask):
            return (np.bincount(S.part_seg, weights=S.part_w * mask, minlength=S.n_seg) / S.seg_len).astype(np.float32)
        fr = pd.DataFrame(dict(frac_observed=share(lv > 0), frac_moderate=share(lv == 2),
                               frac_heavy=share(lv == 3), frac_severe=share(lv == 4)))
        print(f"synthetic {k}: {len(runs)} runs, max share error {self_check(runs, fr, lay):.2e}")


def main():
    global TRAFFIC
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("inputs", nargs="*", help="screenshots or folders of screenshots")
    ap.add_argument("--check", action="store_true",
                    help="compare with the reference shares in <root>/_reference/traffic; write nothing")
    ap.add_argument("--geometry", action="store_true", help="check the driving order against the map")
    ap.add_argument("--synthetic", action="store_true", help="test run building on made-up level arrays")
    ap.add_argument("--seg", type=int, nargs="*", default=[2], help="segments to print with --check")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="dataset root with graph/ (default phase1/output2); "
                    "outputs go to <root>/traffic and <root>/traffic_runs")
    ap.add_argument("--ref", default=None, help="reference shares folder for --check "
                    "(default phase1/output2/_reference/traffic)")
    a = ap.parse_args()
    TRAFFIC = os.path.join(os.path.abspath(a.root), "traffic")
    S, lay = _static()                                   # configure() refuses phase1/output
    if a.geometry:
        geometry_check(S, lay)
    if a.synthetic:
        synthetic_test(S, lay)
    paths = []
    for x in a.inputs:
        paths += sorted(glob.glob(os.path.join(x, "*.png"))) if os.path.isdir(x) else [x]
    if a.check:
        errs = [compare_with_traffic(p, S, lay, a.seg, a.ref)[1:] for p in paths]
        if errs:
            print()
            print(f"max self-check error over {len(errs)} images: {max(e[0] for e in errs):.2e}; "
                  f"runs vs reference shares: "
                  f"{max((e[1] for e in errs if e[1] is not None), default=float('nan')):.2e}")
        return
    for p in paths:
        _worker(p)
    for day in sorted({os.path.basename(os.path.dirname(out_path(p))) for p in paths}):
        files = sorted(glob.glob(os.path.join(TRAFFIC, day, "*.parquet")))
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(os.path.join(TRAFFIC, f"traffic_{day}.parquet"), index=False)
        combine_extra(day)


if __name__ == "__main__":
    main()
