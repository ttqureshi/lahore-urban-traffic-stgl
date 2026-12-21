"""
osm_vs_image.py  (step 1)
Download the OSM road graph and align it to the Google screenshot.

Steps
  1. Download OSM roads as they were on the image date (date taken from the file name).
  2. Draw the OSM roads in the screenshot's pixel grid and auto-align them to the highlighted roads.
  3. Save the alignment (world -> image transform) and the match score.

Usage
    python osm_vs_image.py 2025-06-11_23-54-13.png

Outputs (./osm_check/)
    graph_all_<date>_<tag>.graphml   OSM road graph (downloaded once, then reused)
    scores.json                      alignment transform + how well OSM matches the screenshot

The helpers at the bottom (one or two direction lines per road) are used by graph_traffic.py.
"""
import os, re, sys, json, hashlib
import numpy as np
import cv2
import osmnx as ox
from skimage.morphology import skeletonize

# ------------------------------------------------------------------ settings
IMAGE = sys.argv[1] if len(sys.argv) > 1 else "2025-06-11_23-54-13.png"
OUT = "osm_check"

ZOOM = 15                                   # Google Maps zoom of the screenshot
ANCHOR_PX = (3157, 3830)                    # pixel (x, y) of a known place in the image ...
ANCHOR_LATLON = (31.4834, 74.3256)          # ... and its coordinates (Model Town Park centre)

ROAD_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary",
              "unclassified", "residential"]          # more types = fewer missed roads (slower download)
ROAD_FILTER = '["highway"~"' + "|".join(t for r in ROAD_TYPES for t in (r, r + "_link")) + '"]'

ALIGN_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary"]   # alignment uses only main roads

TOL_PX = 8                     # road counts as matched within this distance (~30 m at zoom 15)
LINE_PX = 5                    # line width when drawing roads for the alignment

# ------------------------------------------------------------------ map projection
def image_date(path):
    m = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(path))
    if not m:
        raise ValueError("Put the date (YYYY-MM-DD) in the image file name.")
    return m.group(1)

def to_world(lat, lon, zoom=ZOOM):
    # Web-Mercator "world pixels" (the projection Google Maps uses)
    n = 256 * 2 ** zoom
    lat = np.radians(np.clip(lat, -85, 85))
    x = (np.asarray(lon) + 180) / 360 * n
    y = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n
    return x, y

def from_world(x, y, zoom=ZOOM):
    n = 256 * 2 ** zoom
    lon = np.asarray(x) / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * np.asarray(y) / n))))
    return lat, lon

def meters_per_px(T, lat):
    # metres per IMAGE pixel (world pixel size divided by the image scale)
    world_m = 156543.03392 * np.cos(np.radians(lat)) / 2 ** ZOOM
    return world_m / np.sqrt(abs(np.linalg.det(T[:2, :2])))

def base_transform():
    wx, wy = to_world(*ANCHOR_LATLON)
    return np.array([[1, 0, ANCHOR_PX[0] - wx], [0, 1, ANCHOR_PX[1] - wy], [0, 0, 1]], float)

def apply(T, pts):
    return pts @ T[:2, :2].T + T[:2, 2]

def image_bbox(T, W, H, margin=0.03):
    inv = np.linalg.inv(T)
    c = inv @ np.array([[0, W, 0, W], [0, 0, H, H], [1, 1, 1, 1]], float)
    lat, lon = from_world(c[0], c[1])
    dlat, dlon = (lat.max() - lat.min()) * margin, (lon.max() - lon.min()) * margin
    return (lon.min() - dlon, lat.min() - dlat, lon.max() + dlon, lat.max() + dlat)   # west, south, east, north


# ------------------------------------------------------------------ screenshot -> highlighted-road mask
def road_mask(img):
    # roads are very saturated and bright (teal ~ H79 S230 V190); parks / fields / hospital areas have
    # similar hues but are much duller, so saturation + brightness separate them
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    teal = (h >= 68) & (h <= 100) & (s > 150) & (v > 130)
    traffic = (((h <= 35) | (h >= 165)) & (s > 170) & (v > 150)).astype(np.uint8)   # yellow / orange / red
    thick = cv2.dilate(cv2.morphologyEx(traffic, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)),
                       np.ones((5, 5), np.uint8))                                   # large red areas
    traffic[thick > 0] = 0
    mask = (teal | (traffic > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 300
    return keep[lab].astype(np.uint8)


# ------------------------------------------------------------------ OSM graph
def download_graph(bbox, date):
    tag = hashlib.md5(ROAD_FILTER.encode()).hexdigest()[:6]          # new filter -> new download
    cache = os.path.join(OUT, f"graph_all_{date}_{tag}.graphml")
    if os.path.exists(cache):
        return ox.load_graphml(cache)
    ox.settings.overpass_settings = f'[out:json][timeout:{{timeout}}]{{maxsize}}[date:"{date}T00:00:00Z"]'
    ox.settings.requests_timeout = 900
    print(f"Downloading OSM roads as of {date} for bbox {np.round(bbox, 4)} ...")
    G = ox.graph_from_bbox(bbox, custom_filter=ROAD_FILTER, truncate_by_edge=True)
    ox.save_graphml(G, cache)
    return G

def edge_world_lines(G):
    # list of (u, v, key, data, world-pixel polyline oriented u -> v)
    out = []
    for u, v, k, d in G.edges(keys=True, data=True):
        if "geometry" in d:
            lon, lat = np.asarray(d["geometry"].xy)
        else:
            lon = np.array([G.nodes[u]["x"], G.nodes[v]["x"]]); lat = np.array([G.nodes[u]["y"], G.nodes[v]["y"]])
        x, y = to_world(lat, lon)
        pts = np.stack([x, y], 1)
        ux, uy = to_world(G.nodes[u]["y"], G.nodes[u]["x"])
        if np.hypot(*(pts[0] - [ux, uy])) > np.hypot(*(pts[-1] - [ux, uy])):
            pts = pts[::-1]                                              # make it run u -> v
        out.append((u, v, k, d, pts))
    return out

def is_main_road(d):
    hw = d.get("highway", "")
    hw = hw if isinstance(hw, list) else [hw]
    return any(str(h).replace("_link", "") in ALIGN_TYPES for h in hw)

def render(polylines, shape, width=LINE_PX):
    canvas = np.zeros(shape, np.uint8)
    for p in polylines:
        if len(p) >= 2:
            cv2.polylines(canvas, [np.round(p).astype(np.int32)], False, 1, width, cv2.LINE_8)
    return canvas


# ------------------------------------------------------------------ alignment
def refine_alignment(mask, world_lines, T0):
    # ECC image alignment (affine) on blurred, downsampled images; coarse -> fine
    T = T0.copy()
    for s, blur in [(8, 9), (4, 5)]:
        small = (mask.shape[1] // s, mask.shape[0] // s)
        tmpl = cv2.GaussianBlur(cv2.resize(mask.astype(np.float32), small, interpolation=cv2.INTER_AREA), (0, 0), blur / 2)
        rend = render([apply(T, p) for p in world_lines], mask.shape)
        inp = cv2.GaussianBlur(cv2.resize(rend.astype(np.float32), small, interpolation=cv2.INTER_AREA), (0, 0), blur / 2)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(tmpl, inp, warp, cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
        except cv2.error:
            print(f"  ECC did not converge at 1/{s} - keeping previous alignment")
            continue
        Wf = np.vstack([warp, [0, 0, 1]]).astype(float)
        Wf[:2, 2] *= s
        T = np.linalg.inv(Wf) @ T
        print(f"  alignment pass 1/{s}: correlation = {cc:.3f}")
    return T


# ------------------------------------------------------------------ scoring
def score(osm_thin, mask_skel, d_to_mask):
    if osm_thin.sum() == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    d_to_osm = cv2.distanceTransform((osm_thin == 0).astype(np.uint8), cv2.DIST_L2, 5)
    p = float((d_to_mask[osm_thin > 0] <= TOL_PX).mean())     # OSM roads kept that are highlighted
    r = float((d_to_osm[mask_skel] <= TOL_PX).mean())         # highlighted roads covered by the graph
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r + 1e-9), 4)}


# ------------------------------------------------------------------ one line or two lines per road?
DIR_SAMPLE_PX = 6        # look across the road every 6 px along it
DIR_WINDOW_PX = 11       # look this far to each side of the OSM centre line
DIR_MIN_SHARE = 0.5      # road is "two lines" if >= 50% of its cross-sections show two separate lines
POOL_PX = 60             # pool cross-sections with neighbouring edges of the same road over ~60 px
MAX_SHIFT_PX = 4         # two-line roads: move the pair at most this far to sit on Google's road centre
MAX_SNAP_PX = 8          # one-line roads: move the line at most this far onto Google's line

def normals(p):
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.stack([-d[:, 1], d[:, 0]], 1)

def offset_line(p, h):
    return p + normals(p) * h

def coloured_road_pixels(img):
    # every highlighted line pixel in the screenshot: teal/green or yellow/orange/red
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    teal = (h >= 68) & (h <= 100) & (s > 150) & (v > 130)
    warm = ((h <= 35) | (h >= 165)) & (s > 150) & (v > 110)
    return teal | warm

def road_key(d):
    # edges with the same name (or same OSM way id when unnamed) belong to the same road
    name = d.get("name")
    if isinstance(name, list):
        name = name[0]
    if name:
        return str(name)
    oid = d.get("osmid")
    return "id:" + str(oid[0] if isinstance(oid, list) else oid) if oid is not None else None

def lines_per_road(polylines, img, one_way=None, road_keys=None, ends=None, return_shift=False):
    """for every road: half the distance between Google's two direction lines (px), or 0 if Google
    shows one line (or nothing). Measured on cross-sections perpendicular to the OSM road.
    OSM cuts a road into many tiny edges at every side street, and labels hide parts of it, so each
    edge also uses the cross-sections of its neighbours on the SAME road (same name) within POOL_PX."""
    on = coloured_road_pixels(img)
    H, W = on.shape
    offs = np.arange(-DIR_WINDOW_PX, DIR_WINDOW_PX + 0.5, 0.5)
    n_e = len(polylines)
    seen, two, gaps, length = np.zeros(n_e), np.zeros(n_e), [[] for _ in range(n_e)], np.zeros(n_e)
    mids = [[] for _ in range(n_e)]                   # where the middle of Google's two lines is (px, + = left)
    ones = [[] for _ in range(n_e)]                   # where Google's single line is (run nearest the OSM line)
    for i, p in enumerate(polylines):
        if len(p) < 2:
            continue
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        L = seg.sum(); length[i] = L
        cum = np.concatenate([[0], np.cumsum(seg)])
        t = np.arange(min(DIR_SAMPLE_PX / 2, L / 2), L, DIR_SAMPLE_PX)
        c = np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], 1)
        # direction from the whole edge where it is too short to have 2 samples
        n = normals(c) if len(c) > 1 else normals(np.array([p[0], p[-1]], float))[:1]
        pts = c[:, None, :] + n[:, None, :] * offs[None, :, None]            # samples x offsets x 2
        xi, yi = np.round(pts[..., 0]).astype(int), np.round(pts[..., 1]).astype(int)
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        prof = np.zeros(xi.shape, bool)
        prof[inside] = on[yi[inside], xi[inside]]
        for row in prof:
            if not row.any():
                continue
            seen[i] += 1
            e = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))     # runs of "on" pixels across the road
            runs = list(zip(e[::2], e[1::2] - 1))
            cs = [offs[(a + b) // 2] for a, b in runs]
            ones[i].append(min(cs, key=abs))                               # Google line nearest to the OSM line
            if one_way is not None and one_way[i]:
                continue                               # one-way ways (each side of a dual road) stay one line
            if len(runs) == 2:
                (a0, a1), (b0, b1) = runs
                if (a1 - a0 + 1) * 0.5 <= 4 and (b1 - b0 + 1) * 0.5 <= 4 and b0 - a1 >= 2:   # two thin lines + gap
                    two[i] += 1
                    gaps[i].append((offs[(b0 + b1) // 2] - offs[(a0 + a1) // 2]) / 2)
                    mids[i].append((offs[(b0 + b1) // 2] + offs[(a0 + a1) // 2]) / 2)

    # neighbours on the same road: edges that share an end node and have the same road key
    nbrs = [[] for _ in range(n_e)]
    if road_keys is not None and ends is not None:
        at_node = {}
        for i, (u, v) in enumerate(ends):
            if road_keys[i] is not None:
                at_node.setdefault((u, road_keys[i]), []).append(i)
                at_node.setdefault((v, road_keys[i]), []).append(i)
        for lst in at_node.values():
            for i in lst:
                nbrs[i].extend(j for j in lst if j != i)

    out, shift = np.zeros(n_e), np.zeros(n_e)
    for i in range(n_e):
        if length[i] == 0:
            continue
        # walk along the same road until about POOL_PX of road is collected
        group, frontier, tot = {i}, [i], length[i]
        while frontier and tot < POOL_PX:
            nxt = []
            for j in frontier:
                for k in nbrs[j]:
                    if k not in group and (one_way is None or one_way[k] == one_way[i]):
                        group.add(k); nxt.append(k); tot += length[k]
            frontier = nxt
        S = sum(seen[j] for j in group); Tw = sum(two[j] for j in group)
        if not (one_way is not None and one_way[i]) and S >= 3 and Tw / S >= DIR_MIN_SHARE:
            out[i] = float(np.median([g for j in group for g in gaps[j]]))
            # OSM centre line vs. Google's road centre: small local alignment error, corrected here
            shift[i] = float(np.clip(np.median([m for j in group for m in mids[j]]), -MAX_SHIFT_PX, MAX_SHIFT_PX))
        else:
            # one line: move it onto Google's line (only where Google draws this road, and only if sure)
            own = ones[i] if len(ones[i]) >= 3 else [m for j in group for m in ones[j]]
            if len(own) >= 3 and np.std(own) <= 2.5:
                shift[i] = float(np.clip(np.median(own), -MAX_SNAP_PX, MAX_SNAP_PX))
    return (out, shift) if return_shift else out


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    date = image_date(IMAGE)
    img = cv2.imread(IMAGE)
    Hh, Ww = img.shape[:2]
    print(f"Image {IMAGE}: {Ww}x{Hh}, date {date}")

    mask = road_mask(img)
    mask_skel = skeletonize(mask > 0)
    d_to_mask = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)

    T0 = base_transform()
    G = download_graph(image_bbox(T0, Ww, Hh), date)
    G = ox.convert.to_undirected(G)
    edges = edge_world_lines(G)
    print(f"OSM graph (undirected): {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    main_lines = [e[4] for e in edges if is_main_road(e[3])]          # dense small streets would confuse alignment
    print(f"  aligning with {len(main_lines)} main-road edges")
    T = refine_alignment(mask, main_lines, T0)
    sc_before = score(render([apply(T0, e[4]) for e in edges], mask.shape, 1), mask_skel, d_to_mask)
    sc_after = score(render([apply(T, e[4]) for e in edges], mask.shape, 1), mask_skel, d_to_mask)

    result = {
        "image": IMAGE, "date": date, "zoom": ZOOM, "road_types": ROAD_TYPES,
        "score_before_alignment": sc_before,
        "score_after_alignment": sc_after,          # recall = highlighted roads covered by OSM (within TOL_PX)
        "graph_all": {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()},
        "transform_world_to_image": np.round(T, 6).tolist(),
        "settings": {"tol_px": TOL_PX, "m_per_px": round(meters_per_px(T, ANCHOR_LATLON[0]), 3)},
    }
    json.dump(result, open(os.path.join(OUT, "scores.json"), "w"), indent=2)
    print("Score before alignment:", sc_before)
    print("Score after alignment :", sc_after, " (recall = share of Google's highlighted roads that OSM covers)")
    print(f"Saved ./{OUT}/scores.json")


if __name__ == "__main__":
    main()
