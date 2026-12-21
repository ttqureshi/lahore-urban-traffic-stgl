"""
qa_extract.py — checks for extract_traffic.py (writes PNGs / prints, changes nothing else).

    python phase1/qa_extract.py side       2025-06-11_19-52-20.png   # which line belongs to which direction
    python phase1/qa_extract.py colours    2025-06-11_19-52-20.png   # brightness of red pixels (heavy vs severe)
    python phase1/qa_extract.py crops      2025-06-11_19-52-20.png   # side-by-side crops of the most congested areas
    python phase1/qa_extract.py failed     2025-06-11_20-56-30.png   # crop around the failed-tile block
    python phase1/qa_extract.py day                                  # sanity stats over the processed day
"""
import os, sys
import numpy as np
import pandas as pd
import cv2
import osmnx as ox

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_traffic as et
import pixels as px

QA = os.path.join(HERE, "output", "qa")
DAY = os.path.join(et.ROOT, "sample_dataset", "2025-06-11")
# BGR colours for drawing: unobserved, free, moderate, heavy, severe
DRAW = {0: (150, 150, 150), 1: (120, 200, 40), 2: (40, 170, 250), 3: (40, 40, 230), 4: (30, 20, 140)}


def heading(xy, at_start):
    """unit direction of the first / last ~15 px of a polyline, pointing along the line"""
    q = xy[:16] if at_start else xy[-16:]
    d = q[-1] - q[0]
    return d / max(np.linalg.norm(d), 1e-9)


# ------------------------------------------------------------------ 1. side test
def side_test(name, S=None, all_levels=None):
    """Where a two-line two-way road continues straight into a one-way carriageway (a dual road starts or ends),
    the one-way piece must carry the same colour as the matching direction line. Compare that agreement for our
    convention (u->v = line LEFT of u->v) and for the opposite one (the old graph_traffic.py)."""
    if all_levels is None:
        S = et.Static()
        all_levels = [et.line_levels(cv2.imread(os.path.join(DAY, nm)), S)[0] for nm in name.split(",")]
    lines = pd.read_parquet(os.path.join(et.GRAPH, "lines_static.parquet"))
    edges = pd.read_parquet(os.path.join(et.GRAPH, "edges_static.parquet"))
    H = ox.load_graphml(os.path.join(et.GRAPH, "osm_main_roads_covered.graphml"))
    levels = None
    seq = lambda li: levels[S.offset[li]:S.offset[li + 1]]
    xy = lambda li: S.samples[li][0]
    e_line = {(r.u, r.v, r.key): r.line_id for r in edges.itertuples()}
    one_way = {e: et.is_one_way(H.edges[e]) for e in e_line}
    W = 15
    votes = {"ours (left)": 0, "old (right)": 0}
    diffs = {"ours (left)": [], "old (right)": []}
    pairs = lines[lines.n_lines == 2].groupby("group")
    for levels, (g, rows) in ((lv, gr) for lv in all_levels for gr in pairs):
        ab = int(rows[rows.side == "ab"].line_id.iloc[0]); ba = int(rows[rows.side == "ba"].line_id.iloc[0])
        r0 = edges[edges.line_id == ab].iloc[0]
        a, b = r0.u, r0.v
        for n, at_start in ((a, True), (b, False)):
            road_dir = heading(xy(ab), at_start)                 # a->b direction near n
            for e in list(H.in_edges(n, keys=True)) + list(H.out_edges(n, keys=True)):
                if not one_way.get(e) or set(e[:2]) == {a, b}:
                    continue
                enters = e[1] == n
                exy = xy(e_line[e])
                ehead = heading(exy, not enters)                 # E's direction near n
                # E must continue the road straight on: entering a / leaving b runs a->b, else b->a
                runs_ab = (enters and n == a) or (not enters and n == b)
                want = road_dir if runs_ab else -road_dir
                if ehead @ want < np.cos(np.radians(40)):
                    continue
                es = seq(e_line[e]); ew = es[-W:] if enters else es[:W]
                for label, (l_ab, l_ba) in {"ours (left)": (ab, ba), "old (right)": (ba, ab)}.items():
                    s = seq(l_ab if runs_ab else l_ba)
                    lw = s[:W] if at_start else s[-W:]
                    if (ew == 0).all() or (lw == 0).all():
                        continue
                    c_e, c_l = (ew > 1).mean(), (lw > 1).mean()
                    diffs[label].append(abs(c_e - c_l))
                # vote only where the two hypotheses disagree
                s_o = seq(ab if runs_ab else ba); s_x = seq(ba if runs_ab else ab)
                lo = s_o[:W] if at_start else s_o[-W:]; lx = s_x[:W] if at_start else s_x[-W:]
                d_o, d_x = abs((ew > 1).mean() - (lo > 1).mean()), abs((ew > 1).mean() - (lx > 1).mean())
                if abs(d_o - d_x) > 0.3:
                    votes["ours (left)" if d_o < d_x else "old (right)"] += 1
    for k in votes:
        print(f"{k:12s}: mean |congested share difference| at {len(diffs[k])} joins = {np.mean(diffs[k]):.3f}; "
              f"wins where the two disagree: {votes[k]}")
    from scipy.stats import binomtest
    a, b = votes["ours (left)"], votes["old (right)"]
    if a + b:
        print(f"continuity test: left wins {a} / {a + b}, two-sided binomial p = {binomtest(a, a + b).pvalue:.2g}")


def queue_test(S, all_levels):
    """Independent check: a jam builds up BEFORE the junction a road drives into, so the congested samples of a
    direction sit nearer its END. Control 1: one-way edges (direction known) must show this end bias.
    Control 2: shared-line two-way edges read one line both ways, so they must come out at exactly 0.5.
    Test: on two-line roads, centroid > 0.5 means our left/right assignment is right, < 0.5 means swapped."""
    from scipy.stats import binomtest
    edges = pd.read_parquet(os.path.join(et.GRAPH, "edges_static.parquet"))
    lines = pd.read_parquet(os.path.join(et.GRAPH, "lines_static.parquet")).set_index("line_id")
    H = ox.load_graphml(os.path.join(et.GRAPH, "osm_main_roads_covered.graphml"))
    kind = []
    for r in edges.itertuples():
        if et.is_one_way(H.edges[(r.u, r.v, r.key)]):
            kind.append("one-way (control)")
        elif lines.n_lines[r.line_id] == 2:
            kind.append("two-line, our assignment")
        else:
            kind.append("shared line (control)")
    res = {k: [] for k in set(kind)}
    for levels in all_levels:
        for r, k in zip(edges.itertuples(), kind):
            seq = levels[S.offset[r.line_id]:S.offset[r.line_id + 1]]
            if r.reverse:
                seq = seq[::-1]
            if len(seq) < 30:                               # too short to say where in the edge the jam is
                continue
            c = seq > 1
            if c.sum() < 5 or c.mean() > 0.8:               # need a jam that does not fill the whole edge
                continue
            res[k].append(np.flatnonzero(c).mean() / (len(seq) - 1))
    for k, v in sorted(res.items()):
        v = np.array(v)
        if not len(v):
            continue
        n_end = int((v > 0.5).sum()); n = int((v != 0.5).sum())
        p = binomtest(n_end, n).pvalue if n else float("nan")
        print(f"queue test {k:26s}: {len(v):5d} edge-images, mean centroid {v.mean():.3f}, "
              f"toward end {n_end}/{n} (p = {p:.2g})")


def sides():
    """both direction tests pooled over every image of the sample day"""
    S = et.Static()
    names = sorted(f for f in os.listdir(DAY) if f.endswith(".png"))
    all_levels = []
    for nm in names:
        all_levels.append(et.line_levels(cv2.imread(os.path.join(DAY, nm)), S)[0])
        print("  levels", nm, flush=True)
    side_test(None, S, all_levels)
    queue_test(S, all_levels)


# ------------------------------------------------------------------ 2. red brightness
def colour_test(name):
    import graph_traffic as gt
    img = cv2.imread(os.path.join(DAY, name))
    S = et.Static()
    old = gt.traffic_levels(img, S.road_dist)
    lv = et.traffic_levels(img, S.road_dist)
    print(f"old rule: heavy {(old == 3).sum()} px, severe {(old == 4).sum()} px | "
          f"new rule: heavy {(lv == 3).sum()} px, severe {(lv == 4).sum()} px")
    lv = old
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = lv >= 3
    v = hsv[..., 2][red]
    hist, edges_ = np.histogram(v, bins=np.arange(100, 260, 10))
    print("V of red traffic pixels (bins of 10):")
    for e, h in zip(edges_[:-1], hist):
        print(f"  {e:3d}-{e + 9:3d}: {h:7d} {'#' * int(60 * h / hist.max())}")
    # centre vs edge of red lines: erode the red mask so only line cores remain
    core = cv2.erode(red.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    print(f"core pixels: {core.sum()}, of which V<170: {(hsv[..., 2][core] < 170).mean():.2%}; "
          f"edge pixels: {(red & ~core).sum()}, of which V<170: {(hsv[..., 2][red & ~core] < 170).mean():.2%}")
    for lab, m in (("heavy", lv == 3), ("severe", lv == 4)):
        b, g, r = [np.median(img[..., c][m]) for c in range(3)]
        print(f"  median BGR of {lab}: ({b:.0f}, {g:.0f}, {r:.0f})  n={m.sum()}")


# ------------------------------------------------------------------ 3. crops
def draw_segments(S, levels, shape, seg_level=None):
    """draw every segment part along its drawing line: per-sample level, or one colour per segment"""
    canvas = np.full(shape + (3,), 255, np.uint8)
    lv = levels[S.part_idx]
    if seg_level is not None:
        lv = seg_level[S.part_seg]
    x, y = S.qx[S.part_idx], S.qy[S.part_idx]
    for level in (0, 1, 2, 3, 4):                      # congested drawn last, on top
        m = lv == level
        pts = np.stack([x[m], y[m]], 1)
        for p in pts:
            cv2.circle(canvas, (int(p[0]), int(p[1])), 2, DRAW[level], -1)
    return canvas


def dominant_level(df):
    """one colour per segment for the third panel: worst level covering >= 20 % of the observed length"""
    out = np.where(df.frac_observed >= 0.5, 1, 0)
    for lvl, col in ((2, "frac_moderate"), (3, "frac_heavy"), (4, "frac_severe")):
        out = np.where((df.frac_observed >= 0.5) & (df[col] >= 0.2 * df.frac_observed), lvl, out)
    return out


def crop_panels(img, panels, x0, y0, size, path, title):
    tiles = [p[y0:y0 + size, x0:x0 + size] for p in [img] + panels]
    out = np.hstack([np.pad(t, ((30, 0), (0, 10), (0, 0)), constant_values=255) for t in tiles])
    cv2.putText(out, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(path, out)
    print("  wrote", path)


def crops(name, n=4, size=1000):
    os.makedirs(QA, exist_ok=True)
    S = et.Static()
    img = cv2.imread(os.path.join(DAY, name))
    levels, _ = et.line_levels(img, S)
    df, _ = et.extract_image(os.path.join(DAY, name), S)
    shape = img.shape[:2]
    fine = draw_segments(S, levels, shape)
    coarse = draw_segments(S, levels, shape, dominant_level(df))
    # pick the windows with the most heavy/severe samples (grid of size/2, non-overlapping picks)
    cong = levels >= 3
    gx, gy = S.qx[cong] // (size // 2), S.qy[cong] // (size // 2)
    cnt = pd.Series(1, index=pd.MultiIndex.from_arrays([gx, gy])).groupby(level=[0, 1]).sum().sort_values(ascending=False)
    picked = []
    for (cx, cy), _ in cnt.items():
        x0, y0 = int(max(0, min(cx * size // 2 - size // 4, shape[1] - size))), int(max(0, min(cy * size // 2 - size // 4, shape[0] - size)))
        if all(abs(x0 - a) >= size or abs(y0 - b) >= size for a, b in picked):
            picked.append((x0, y0))
        if len(picked) == n:
            break
    stem = os.path.splitext(name)[0]
    for i, (x0, y0) in enumerate(picked):
        crop_panels(img, [fine, coarse], x0, y0, size, os.path.join(QA, f"{stem}_crop{i + 1}_x{x0}_y{y0}.png"),
                    f"{name} x={x0} y={y0} | screenshot | extracted per sample (grey = unobserved) | per segment")


# ------------------------------------------------------------------ 3b. light crops from the saved parquet only
def seg_crops(name, windows):
    """screenshot | segments coloured from the saved per-image parquet (dominant level; grey = unobserved).
    Each direction is drawn 2 px to its LEFT so both directions of a two-way road are visible.
    Needs no traffic extraction, only the image, segments.parquet and the result file (low memory)."""
    from shapely import wkt
    os.makedirs(QA, exist_ok=True)
    img = cv2.imread(os.path.join(DAY, name))
    df = pd.read_parquet(et.out_path(os.path.join(DAY, name)))
    segs = pd.read_parquet(os.path.join(et.GRAPH, "segments.parquet"), columns=["seg_id", "geometry_wkt"])
    T = px.load_transform()
    lvl = dominant_level(df)
    canvas = np.full(img.shape, 255, np.uint8)
    order = np.argsort(lvl, kind="stable")                  # congested drawn on top
    for i in order:
        p = px.lonlat_to_px(wkt.loads(segs.geometry_wkt[i]).coords, T)
        if len(p) < 2:
            continue
        q, _ = px.resample(p, 2.0)
        t = np.gradient(q, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        q = q - 2.0 * np.stack([-t[:, 1], t[:, 0]], 1)      # -normal = LEFT of travel in image coords
        cv2.polylines(canvas, [np.round(q).astype(np.int32)], False, DRAW[int(lvl[i])], 3, cv2.LINE_AA)
    stem = os.path.splitext(name)[0]
    for x0, y0, size in windows:
        crop_panels(img, [canvas], x0, y0, size, os.path.join(QA, f"{stem}_segments_x{x0}_y{y0}.png"),
                    f"{name} | screenshot | per segment from parquet (grey = unobserved)")
    return img, df


def failed_crop(name, size=1400):
    os.makedirs(QA, exist_ok=True)
    S = et.Static()
    img = cv2.imread(os.path.join(DAY, name))
    failed = px.failed_tile_mask(img)
    levels, frac = et.line_levels(img, S)
    df, _ = et.extract_image(os.path.join(DAY, name), S)
    ys, xs = np.nonzero(failed)
    print(f"failed area {frac:.1%}; bbox x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")
    inside = failed[S.qy, S.qx]
    print(f"samples inside failed block: {inside.sum()}, of which observed: {(levels[inside] > 0).sum()}")
    # segments fully inside the block must have frac_observed == 0
    seg_inside = np.bincount(S.part_seg, weights=S.part_w * inside[S.part_idx], minlength=S.n_seg) / S.seg_len
    full = seg_inside > 0.99
    print(f"segments >99 % inside the block: {full.sum()}, max frac_observed among them: "
          f"{df.frac_observed[full].max() if full.any() else float('nan'):.3f}")
    fine = draw_segments(S, levels, img.shape[:2])
    cx, cy = int(xs.min()), int(ys.min())          # straddle the block's top-left corner
    x0, y0 = max(0, min(cx - size // 2, img.shape[1] - size)), max(0, min(cy - size // 2, img.shape[0] - size))
    crop_panels(img, [fine], x0, y0, size, os.path.join(QA, f"{os.path.splitext(name)[0]}_failed_x{x0}_y{y0}.png"),
                f"{name} failed tiles | screenshot | extracted (grey = unobserved)")


# ------------------------------------------------------------------ 4. day stats
def day_stats():
    tr = pd.read_parquet(os.path.join(et.TRAFFIC, "traffic_2025-06-11.parquet"))
    ts = pd.read_parquet(os.path.join(et.TRAFFIC, "timestamps.parquet"))
    segs = pd.read_parquet(os.path.join(et.GRAPH, "segments.parquet"))
    pd.set_option("display.width", 160)
    print(ts.assign(time=ts.timestamp.dt.strftime("%H:%M")).drop(columns=["timestamp"]).to_string(index=False))
    tr["obs"] = tr.frac_observed >= 0.5
    tr["cong"] = (tr.frac_moderate + tr.frac_heavy + tr.frac_severe) / tr.frac_observed.where(tr.frac_observed > 0)
    tr["hour"] = tr.timestamp.dt.hour
    by_hour = tr.groupby("hour").agg(share_observed=("obs", "mean"), mean_congested_share=("cong", "mean"),
                                     heavy_or_severe=("frac_severe", "mean"))
    by_hour["heavy_or_severe"] = tr.groupby("hour").apply(lambda d: ((d.frac_heavy + d.frac_severe) /
                                                          d.frac_observed.where(d.frac_observed > 0)).mean())
    print(by_hour.round(4))
    never = tr.groupby("seg_id").frac_observed.max()
    nv = never[never == 0].index
    print(f"segments never observed (frac_observed = 0 in every image): {len(nv)}")
    low = never[never < 0.5].index
    print(f"segments never >= 50 % observed: {len(low)}")
    if len(low):
        print(segs.set_index("seg_id").loc[low, ["name", "road_type", "length_m", "google_coverage"]].head(20))
    sstat = pd.read_parquet(os.path.join(et.GRAPH, "segments_static.parquet"))
    print(f"direction_observed: {sstat.direction_observed.sum()} / {len(sstat)} segments")


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "segcrops":                       # segcrops IMAGE x0,y0,size [x0,y0,size ...]
        seg_crops(arg, [tuple(map(int, w.split(","))) for w in sys.argv[3:]]); sys.exit()
    if cmd == "sides":
        sides(); sys.exit()
    {"side": side_test, "colours": colour_test, "crops": crops, "failed": failed_crop,
     "day": lambda _: day_stats()}[cmd](arg)
