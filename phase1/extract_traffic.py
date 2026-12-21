"""
extract_traffic.py — Phase 1, step 2: read the traffic colour of every road segment from a screenshot.

For every segment (graph node from build_graph.py) and every screenshot we store
    frac_observed   share of the segment's length that lies on a Google traffic line and is NOT inside a
                    failed (blank) map tile. Roads hidden by failed tiles are unobserved, never "free".
    frac_moderate   share of the length drawn yellow / orange
    frac_heavy      share drawn red
    frac_severe     share drawn dark red
    (free = frac_observed - the three others; it is not stored)

Colour thresholds, map matching and run cleaning are from our first prototype (prototype/)
(prototype/graph_traffic.py: traffic_levels, match_traffic, clean). What is new here:
  * the drawing lines (one centre line, or a left + right line per road) are measured ONCE on several good
    reference screenshots and cached, so every image is read on exactly the same lines;
  * nothing is "free" by default: a point counts only if a Google line is really there and the tile loaded;
  * the two direction lines of a two-way road: Pakistan drives on the LEFT, so u->v traffic is taken from the
    line on the left of u->v. The old code took the line at +normal, which in image coordinates (y down) is
    on the RIGHT. qa_extract.py "side" checks this on dual-carriageway joins (weakly in favour of left);
  * heavy vs severe is judged on the line core (fixes anti-aliased heavy borders read as severe);
  * a short gap between two traffic runs is split between them instead of filled with the worse level;
  * results are added up per segment by length, using segment_parts.parquet.

Usage (from the project folder):
    python phase1/extract_traffic.py --static                 # (re)build the cached lines (once)
    python phase1/extract_traffic.py sample_dataset/2025-06-11 [--workers 2]
    python phase1/extract_traffic.py sample_dataset/2025-06-11/2025-06-11_19-52-20.png

Outputs
    phase1/output/graph/lines_static.parquet      one row per drawing line (pixel polyline, side, n_lines)
    phase1/output/graph/edges_static.parquet      directed OSM edge -> drawing line (+ reversed or not)
    phase1/output/graph/segments_static.parquet   seg_id, direction_observed, direction_share
    phase1/output/traffic/<date>/<image>.parquet  one row per segment (resumable: existing files are skipped)
    phase1/output/traffic/traffic_<date>.parquet  all images of the day, long format
    phase1/output/traffic/timestamps.parquet      one row per image (file, timestamp, failed_tile_frac, ...)

Time stamps: file names are local Pakistan time (Asia/Karachi, UTC+5, no daylight saving) - an assumption,
the screenshots carry no time zone.
"""
import os, sys, re, json, time, glob, argparse, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import cv2
import osmnx as ox

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "prototype"))
_argv, sys.argv = sys.argv, sys.argv[:1]           # the old scripts read sys.argv[1] when imported
import graph_traffic as gt                          # our first prototype (prototype/): colours, matching, cleaning
import osm_vs_image as ovi                          # our first prototype (prototype/): one or two lines per road
sys.argv = _argv
import roadgraph as gl
import pixels as px
import fast_read as fr                              # same rules as the old functions, faster / less memory

GRAPH = os.path.join(HERE, "output", "graph")
TRAFFIC = os.path.join(HERE, "output", "traffic")
REF_DIR = os.path.join(ROOT, "sample_dataset", "2025-06-11")
# same good screenshots (no failed tiles; afternoon, evening, night) build_graph.py used for coverage
REF_IMAGES = ["2025-06-11_14-11-15.png", "2025-06-11_16-07-24.png", "2025-06-11_18-15-48.png",
              "2025-06-11_19-52-20.png", "2025-06-11_22-01-26.png", "2025-06-11_23-54-13.png"]

TZ = "Asia/Karachi"
STEP = gt.STEP                 # 1 px between samples along a line (as the old code)
LEFT_HAND_TRAFFIC = True       # Pakistan: u->v traffic is drawn on the line LEFT of u->v (checked in QA)
LEVEL_NAMES = {2: "moderate", 3: "heavy", 4: "severe"}


# ------------------------------------------------------------------ static part: the drawing lines
def is_one_way(d):
    return str(d.get("oneway", False)).lower() in ("true", "yes", "1")


def line_groups(H, T):
    """Pair the two directions of every two-way road piece (they share one geometry in OSM).
    Returns one dict per road piece: a, b (= from_node, other node), its directed edges, pixel centre line a->b.
    One-way ways (including each side of a dual carriageway) are a group of their own."""
    groups, used = [], set()
    for u, v, k, d in H.edges(keys=True, data=True):
        if (u, v, k) in used:
            continue
        used.add((u, v, k))
        twin = None
        if not is_one_way(d):
            for kk, dd in H.get_edge_data(v, u, default={}).items():
                if (v, u, kk) not in used and not is_one_way(dd) and abs(float(dd["length"]) - float(d["length"])) < 1:
                    twin = (v, u, kk); used.add(twin); break
        p = px.lonlat_to_px(gl.geometry(H, u, v, d).coords, T)
        groups.append(dict(a=u, b=v, fwd=(u, v, k), rev=twin, one_way=is_one_way(d),
                           road_key=ovi.road_key(d), centre=p))
    return groups


def measure_lines(groups):
    """Run the old lines_per_road() on every reference screenshot and take the majority / median, so a road
    hidden by a label or a jam on one image still gets the right answer from the others."""
    centre = [g["centre"] for g in groups]
    one_way = [g["one_way"] or g["rev"] is None for g in groups]   # a lone direction can only be one line
    keys = [g["road_key"] for g in groups]
    ends = [(g["a"], g["b"]) for g in groups]
    halves, shifts = [], []
    for name in REF_IMAGES:
        img = cv2.imread(os.path.join(REF_DIR, name))
        h, s = ovi.lines_per_road(centre, img, one_way, keys, ends, return_shift=True)
        halves.append(h); shifts.append(s)
        print(f"  lines measured on {name}: {int((h > 0).sum())} road pieces with two lines")
    halves, shifts = np.array(halves), np.array(shifts)
    two = (halves > 0).mean(0) >= 0.5
    n_lines = np.where(two, 2, 1)
    half = np.array([np.median(halves[halves[:, i] > 0, i]) if two[i] else 0.0 for i in range(len(groups))])
    # shift: median over the references that agree with the decision
    shift = np.array([np.median(shifts[(halves[:, i] > 0) == two[i], i]) for i in range(len(groups))])
    return n_lines, half, shift


def build_static():
    """Build and cache the drawing lines and the static direction table (run once)."""
    T = px.load_transform()
    H = ox.load_graphml(os.path.join(GRAPH, "osm_main_roads_covered.graphml"))
    groups = line_groups(H, T)
    print(f"{H.number_of_edges()} directed edges -> {len(groups)} road pieces "
          f"({sum(g['rev'] is not None for g in groups)} two-way pairs)")
    n_lines, half, shift = measure_lines(groups)

    line_rows, edge_rows = [], []
    for gi, g in enumerate(groups):
        p = g["centre"]
        if n_lines[gi] == 2:
            # ovi.offset_line(+h) moves a line to image-normal (-dy, dx). Image y points DOWN, so +h is on the
            # RIGHT of a->b on the map. With left-hand traffic, a->b uses the -h line.
            sign = -1 if LEFT_HAND_TRAFFIC else 1
            sides = [("ab", ovi.offset_line(p, shift[gi] + sign * half[gi])),
                     ("ba", ovi.offset_line(p, shift[gi] - sign * half[gi]))]
        else:
            sides = [("both", ovi.offset_line(p, shift[gi]))]
        ids = {}
        for side, q in sides:
            ids[side] = len(line_rows)
            line_rows.append(dict(line_id=len(line_rows), group=gi, side=side, n_lines=int(n_lines[gi]),
                                  half_gap_px=round(float(half[gi]), 2), shift_px=round(float(shift[gi]), 2),
                                  x=q[:, 0].astype(np.float32), y=q[:, 1].astype(np.float32)))
        # each directed edge reads one line; the b->a direction reads it backwards
        two = n_lines[gi] == 2
        u, v, k = g["fwd"]
        edge_rows.append(dict(u=u, v=v, key=k, line_id=ids["ab" if two else "both"], reverse=False,
                              direction_observed=bool(g["one_way"] or two)))
        if g["rev"] is not None:
            u, v, k = g["rev"]
            edge_rows.append(dict(u=u, v=v, key=k, line_id=ids["ba" if two else "both"], reverse=True,
                                  direction_observed=bool(two)))
    lines = pd.DataFrame(line_rows)
    edges = pd.DataFrame(edge_rows)

    # per segment: share of its length whose direction is really seen on its own
    parts = pd.read_parquet(os.path.join(GRAPH, "segment_parts.parquet"))
    parts = parts.merge(edges[["u", "v", "key", "direction_observed"]], on=["u", "v", "key"], how="left")
    assert parts.direction_observed.notna().all(), "a segment part has no drawing line"
    parts["w"] = parts.length_m * parts.direction_observed
    seg = parts.groupby("seg_id").agg(w=("w", "sum"), L=("length_m", "sum"))
    seg_static = pd.DataFrame(dict(seg_id=seg.index, direction_share=(seg.w / seg.L).round(3).values))
    seg_static["direction_observed"] = seg_static.direction_share >= 0.5

    lines.to_parquet(os.path.join(GRAPH, "lines_static.parquet"))
    edges.to_parquet(os.path.join(GRAPH, "edges_static.parquet"))
    # share of each segment inside the screenshot (segments at the map border can run outside it)
    seg_static["frac_in_image"] = Static().seg_in_image.round(3)
    seg_static.to_parquet(os.path.join(GRAPH, "segments_static.parquet"))
    print(f"saved {len(lines)} drawing lines ({int((lines.n_lines == 2).sum() / 2)} road pieces with two lines), "
          f"{len(edges)} directed edges; direction_observed for "
          f"{int(seg_static.direction_observed.sum())} / {len(seg_static)} segments")


class Static:
    """Everything that is the same for every image, loaded once per process."""
    def __init__(self, shape=(7600, 6800)):
        if not os.path.exists(os.path.join(GRAPH, "lines_static.parquet")):
            build_static()
        lines = pd.read_parquet(os.path.join(GRAPH, "lines_static.parquet"))
        edges = pd.read_parquet(os.path.join(GRAPH, "edges_static.parquet"))
        parts = pd.read_parquet(os.path.join(GRAPH, "segment_parts.parquet"))
        self.segs = pd.read_parquet(os.path.join(GRAPH, "segments.parquet"), columns=["seg_id", "length_m"])
        self.n_seg = int(self.segs.seg_id.max()) + 1
        self.m_px = ovi.meters_per_px(px.load_transform(), ovi.ANCHOR_LATLON[0])
        self.max_gap = max(1, int(gt.MAX_GAP_M / self.m_px / STEP))
        self.min_run = max(1, int(gt.MIN_RUN_M / self.m_px / STEP))
        self.end_run = int(gt.END_RUN_PX / STEP)

        # samples every 1 px along every drawing line, all lines concatenated into one array
        self.samples = [gt.sample(np.stack([r.x, r.y], 1).astype(float)) for r in lines.itertuples()]
        self.offset = np.r_[0, np.cumsum([len(xy) for xy, _ in self.samples])]
        allxy = np.vstack([xy for xy, _ in self.samples])
        H, W = shape
        # long OSM edges at the map border run past the screenshot: those samples can never be observed
        self.inside = (allxy[:, 0] >= 0) & (allxy[:, 0] <= W - 1) & (allxy[:, 1] >= 0) & (allxy[:, 1] <= H - 1)
        self.qx = np.clip(np.round(allxy[:, 0]).astype(int), 0, W - 1)
        self.qy = np.clip(np.round(allxy[:, 1]).astype(int), 0, H - 1)

        # old traffic_mask wants "distance to the nearest line"; it only tests <= ROAD_SNAP_PX, so a 0/255
        # uint8 image is enough and costs 50 MB instead of 200 MB of floats
        line_px = np.zeros(shape, np.uint8)
        for xy, _ in self.samples:
            cv2.polylines(line_px, [np.round(xy).astype(np.int32)], False, 1, 1, cv2.LINE_8)
        near = cv2.dilate(line_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gt.ROAD_SNAP_PX + 1,) * 2))
        self.road_dist = np.where(near > 0, 0, 255).astype(np.uint8)
        self.near_road = near > 0
        self.index = fr.LineIndex(self.samples)        # KD-tree of all line samples, built once

        # for every segment part: which global samples it covers, and how many metres each one stands for
        e_line = {(r.u, r.v, r.key): (r.line_id, r.reverse) for r in edges.itertuples()}
        idx, seg, w = [], [], []
        for r in parts.itertuples():
            li, rev = e_line[(r.u, r.v, r.key)]
            n = self.offset[li + 1] - self.offset[li]
            i0, i1 = int(round(r.frac_from * (n - 1))), int(round(r.frac_to * (n - 1)))
            local = np.arange(i0, max(i1, i0) + 1)     # at least one sample, even for a tiny part
            if rev:                                     # b->a reads its line backwards
                local = n - 1 - local
            idx.append(self.offset[li] + local)
            seg.append(np.full(len(local), r.seg_id))
            w.append(np.full(len(local), r.length_m / len(local)))
        self.part_idx, self.part_seg, self.part_w = np.concatenate(idx), np.concatenate(seg), np.concatenate(w)
        # bookkeeping for extract_runs.py (does not change any result): samples per part row, and the part table
        self.part_n = np.array([len(i) for i in idx])
        self.parts = parts[["seg_id", "part", "length_m"]].reset_index(drop=True)
        self.seg_len = np.bincount(self.part_seg, weights=self.part_w, minlength=self.n_seg)
        self.seg_in_image = np.bincount(self.part_seg, weights=self.part_w * self.inside[self.part_idx],
                                        minlength=self.n_seg) / self.seg_len


# ------------------------------------------------------------------ per image
SEVERE_V = 205   # red lines: heavy core RGB (242, 78, 66) V=242, severe core RGB (169, 39, 39) V=169 -> split midway


def traffic_levels(img, road_dist):
    """The old gt.traffic_levels with one fix for heavy vs severe.
    The old rule splits red at V=170, one unit above the severe colour (V=169), and judges every pixel alone.
    The anti-aliased border of a bright-red (heavy) line blends into the dark-grey map and drops below V=170,
    so heavy lines got a severe rim (and match_traffic keeps the max level, so severe won).
    Here a red pixel takes the brightness of the brightest red pixel next to it (3x3, i.e. the line core),
    and the split is midway between the two real colours."""
    lv = gt.traffic_levels(img, road_dist)            # 2 / 3 / 4 exactly as before (mask, hue rules)
    red = lv >= 3
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    v_core = cv2.dilate(np.where(red, v, 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    lv[red & (v_core >= SEVERE_V)] = 3
    lv[red & (v_core < SEVERE_V)] = 4
    return lv


def clean(lv, max_gap, min_run, end_run):
    """The old gt.clean with one fix: a short free gap between two traffic runs is split between them
    (each half takes its nearer neighbour's level). The old code filled the whole gap with the WORSE level,
    so one dark-red speck at a junction spread dark red over up to 40 m of a red road."""
    lv = lv.copy()
    r = gt.runs(lv)
    for k in range(1, len(r) - 1):
        a, b, val = r[k]
        if val == 1 and b - a + 1 <= max_gap and r[k - 1][2] > 1 and r[k + 1][2] > 1:
            mid = (a + b + 1) // 2
            lv[a:mid], lv[mid:b + 1] = r[k - 1][2], r[k + 1][2]
    return gt.clean(lv, 0, min_run, end_run)          # max_gap=0: only the old noise / junction-end rules


def image_time(path):
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})", os.path.basename(path))
    return pd.Timestamp(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}").tz_localize(TZ)


def line_levels(img, S):
    """Level (0 = unobserved, 1 = free, 2-4 = moderate/heavy/severe) at every sample of every drawing line."""
    failed = fr.failed_tile_mask(img)
    m = fr.hsv_masks(img)                              # one HSV conversion, reused by every step below
    lv_img = fr.traffic_levels(m, S.near_road, SEVERE_V)
    lv_img[failed] = 0
    marks = fr.match_traffic(lv_img, m["line"], S.index)
    del lv_img

    # "a Google line is here": any traffic-line pixel (green or warm) within LINE_TOL_PX, tile not failed
    tol = 2 * px.LINE_TOL_PX + 1
    on_line = cv2.dilate(m["line"].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tol, tol)))
    del m
    observed = (on_line[S.qy, S.qx] > 0) & ~failed[S.qy, S.qx] & S.inside
    failed_at = failed[S.qy, S.qx]

    levels = np.ones(S.offset[-1], np.uint8)
    levels[failed_at | ~S.inside] = 0               # 0 is not "free", so clean() never bridges across it
    for li, mk in marks.items():                       # lines without any colour stay free: nothing to clean
        a, b = S.offset[li], S.offset[li + 1]
        lv = levels[a:b]
        for i, level in mk.items():
            if lv[i] > 0:
                lv[i] = max(lv[i], level)
        levels[a:b] = clean(lv, S.max_gap, S.min_run, S.end_run)
    observed |= levels > 1                             # a matched colour is a Google line by definition
    levels[~observed] = 0
    return levels, float(failed.mean())


def extract_image(path, S):
    """One screenshot -> DataFrame with one row per segment, plus a dict of image-level info."""
    t0 = time.time()
    img = cv2.imread(path)
    assert img is not None, f"cannot read {path}"
    levels, failed_frac = line_levels(img, S)
    del img
    lv = levels[S.part_idx]
    def share(mask):
        return (np.bincount(S.part_seg, weights=S.part_w * mask, minlength=S.n_seg) / S.seg_len).astype(np.float32)
    ts = image_time(path)
    df = pd.DataFrame(dict(timestamp=ts, seg_id=np.arange(S.n_seg, dtype=np.int32),
                           frac_observed=share(lv > 0), frac_moderate=share(lv == 2),
                           frac_heavy=share(lv == 3), frac_severe=share(lv == 4)))
    info = dict(file=os.path.basename(path), timestamp=ts, failed_tile_frac=round(failed_frac, 4),
                n_segments_observed=int((df.frac_observed >= 0.5).sum()),
                seconds=round(time.time() - t0, 1))
    return df, info


# ------------------------------------------------------------------ files
def out_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return os.path.join(TRAFFIC, stem[:10], stem + ".parquet")


def save_image(df, info, path):
    """per-image parquet; the image-level info rides along as parquet metadata (keeps runs resumable)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"image_info"] = json.dumps({k: str(v) for k, v in info.items()}).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)


_S = None
def _worker(path):
    global _S
    if _S is None:
        _S = Static()
    out = out_path(path)
    if os.path.exists(out):
        return out, None
    df, info = extract_image(path, _S)
    save_image(df, info, out)
    import psutil
    info["peak_mem_gb"] = round(psutil.Process().memory_info().peak_wset / 1e9, 2) if os.name == "nt" else None
    print(f"  {info['file']}: {info['seconds']} s, failed tiles {info['failed_tile_frac']:.1%}, "
          f"{info['n_segments_observed']} segments observed, peak {info['peak_mem_gb']} GB", flush=True)
    return out, info


def combine():
    """Gather the per-image files into traffic_<date>.parquet and rebuild timestamps.parquet."""
    infos = []
    for day in sorted(d for d in os.listdir(TRAFFIC) if os.path.isdir(os.path.join(TRAFFIC, d))):
        files = sorted(glob.glob(os.path.join(TRAFFIC, day, "*.parquet")))
        pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) \
          .to_parquet(os.path.join(TRAFFIC, f"traffic_{day}.parquet"), index=False)
        for f in files:
            info = json.loads(pq.read_schema(f).metadata[b"image_info"])
            infos.append(info)
    ts = pd.DataFrame(infos)
    ts["timestamp"] = pd.to_datetime(ts.timestamp)                       # keeps the +05:00 offset
    ts["timestamp"] = ts.timestamp.dt.tz_convert(TZ)
    for c in ["failed_tile_frac", "seconds"]:
        ts[c] = ts[c].astype(float)
    ts["n_segments_observed"] = ts.n_segments_observed.astype(int)
    ts = ts.sort_values("timestamp").reset_index(drop=True)
    ts.to_parquet(os.path.join(TRAFFIC, "timestamps.parquet"), index=False)
    return ts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("inputs", nargs="*", help="screenshots or folders of screenshots")
    ap.add_argument("--static", action="store_true", help="rebuild the cached drawing lines")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (each needs ~2-3 GB RAM)")
    a = ap.parse_args()
    if a.static:
        build_static()
    paths = []
    for x in a.inputs:
        paths += sorted(glob.glob(os.path.join(x, "*.png"))) if os.path.isdir(x) else [x]
    if not paths:
        return
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            list(pool.imap_unordered(_worker, paths))
    else:
        for p in paths:
            _worker(p)
    ts = combine()
    print(f"{len(paths)} images in {time.time() - t0:.0f} s; timestamps.parquet has {len(ts)} images")


if __name__ == "__main__":
    main()
