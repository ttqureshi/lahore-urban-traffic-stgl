"""
graph_traffic.py  (step 2, run after osm_vs_image.py)
Put the Google screenshot's traffic colours INTO the OSM road graph and save two graphs + two viewers.

Every road is GREEN by default; only yellow/orange and red are read from the screenshot.
Each red / yellow piece is map-matched to the OSM road running in the same direction.
Where Google draws one line per driving direction, each direction gets its own colours.

Usage
    python graph_traffic.py 2025-06-11_23-54-13.png

Needs (from osm_vs_image.py): osm_check/graph_all_<date>_*.graphml and osm_check/scores.json

Outputs (./osm_check/)
  graph_undirected_<date>.graphml.gz   ONE edge per road piece (as in OSM)
      from_node              node where the edge starts; all fractions are measured from here
      traffic_left_segments  traffic going from_node -> other node   ([[from, to, level], ...],
      traffic_right_segments traffic going other node -> from_node    from / to = 0..1 from from_node)
      left_direction, right_direction   the same written out, e.g. "86104421->3337124311"
      n_lines                2 = Google shows one line per direction (left / right can differ)
                             1 = Google shows one line for both (left = right)
      half_gap_px, centre_shift_px      where Google's lines are (pixels of this screenshot, for drawing)
  graph_directed_<date>.graphml.gz     ONE edge per driving direction (u -> v)
      traffic_segments       traffic on this direction, [[from, to, level], ...] measured from u
      n_lines                as above
      (a one-way road has only its own direction; a two-way road has u -> v and v -> u)
  lines_undirected_<date>.js, lines_directed_<date>.js   the graphs as vectors for the two viewers
  Levels: free = green, moderate = yellow/orange, heavy = red, severe = dark red.
"""
import os, sys, json, glob, ast
import numpy as np
import cv2
import networkx as nx
import osmnx as ox
from shapely.geometry import LineString
from skimage.morphology import skeletonize
import osm_vs_image as ovi

IMAGE = sys.argv[1] if len(sys.argv) > 1 else "2025-06-11_23-54-13.png"
OUT = ovi.OUT

# reading the screenshot
ROAD_SNAP_PX = 8     # a traffic piece must lie (>= 60 %) within this distance of an OSM road
STEP = 1.0           # sample every 1 px along a line
MAX_GAP_M = 40       # bridge gaps inside a red / yellow run shorter than this (labels, icons)
MIN_RUN_M = 8        # drop red / yellow runs shorter than this (noise)
END_RUN_PX = 6       # a run touching the end of a longer edge must be longer than this (else junction bleed)

# drawing (viewers only, the graphs are not changed by this)
SPREAD_PX = 5        # the two sides of a dual road are drawn at least this far apart
MAX_PUSH_PX = 2      # ... and no line is moved more than this
DIRECTED_OFFSET_PX = 1.5   # directed viewer: each direction drawn this far to its LEFT (Pakistan drives left)

LEVELS = ["none", "free", "moderate", "heavy", "severe"]
COLOURS = {"free": "#28e6aa", "moderate": "#faaa28", "heavy": "#e62828", "severe": "#8c141e"}


# ------------------------------------------------------------------ screenshot -> traffic level per pixel
def traffic_mask(img, road_dist=None):
    """thin, line-shaped, bright & saturated red / orange / yellow pixels (traffic lines only).
    road_dist (optional): distance (px) to the nearest OSM road; pieces must lie on a road."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    warm = (((h <= 35) | (h >= 165)) & (s > 150) & (v > 110)).astype(np.uint8)
    # drop filled areas (hospital polygons, large icons)
    thick = cv2.dilate(cv2.morphologyEx(warm, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), np.ones((7, 7), np.uint8))
    warm[thick > 0] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(warm, 8)
    area = stats[:, cv2.CC_STAT_AREA]
    skel = skeletonize(warm > 0)
    skel_len = np.bincount(lab[skel], minlength=n)                    # centre-line length per piece
    on_road = np.ones(n)
    if road_dist is not None:
        near = skel & (road_dist <= ROAD_SNAP_PX)
        on_road = np.bincount(lab[near], minlength=n) / np.maximum(skel_len, 1)
    # Google's highlighted road line (teal) around each piece: tiny real traffic dashes sit INSIDE that
    # line (between green parts), letters / icon edges do not
    teal = ((h >= 68) & (h <= 100) & (s > 150) & (v > 130)).astype(np.uint8)
    teal_near = cv2.dilate(teal, np.ones((5, 5), np.uint8)) > 0
    touches_line = np.bincount(lab[teal_near & (lab > 0)], minlength=n) > 0
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if area[i] < 3 or on_road[i] < 0.6:
            continue
        if area[i] >= 40:
            # bigger pieces: thin along their whole centre line -> a line (also X / T / curved shapes)
            keep[i] = area[i] / max(skel_len[i], 1) <= 9      # main-road traffic lines are 4-7 px wide
        else:
            # small pieces (could be letters): clearly elongated, or a short dash inside Google's road line
            x, y, w, hh = stats[i, :4]
            ys, xs = np.nonzero(lab[y:y + hh, x:x + w] == i)
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            elongated = max(rw, rh) / max(min(rw, rh), 1) >= 2.5 and min(rw, rh) <= 9
            keep[i] = (area[i] >= 8 and elongated) or (touches_line[i] and min(rw, rh) <= 7)
    return keep[lab]

def traffic_levels(img, road_dist=None):
    """0 = no traffic colour, 2 = yellow/orange, 3 = red, 4 = dark red"""
    t = traffic_mask(img, road_dist)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, v = hsv[..., 0].astype(int), hsv[..., 2].astype(int)
    lv = np.zeros(t.shape, np.uint8)
    lv[t & (h >= 12) & (h <= 35)] = 2
    red = t & ((h < 12) | (h >= 165))
    lv[red & (v >= 170)] = 3
    lv[red & (v < 170)] = 4
    return lv

def sample(p, step=STEP):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    L = seg.sum()
    n = max(2, int(L / step) + 1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, L, n)
    return np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], 1), L

def runs(a):
    out, i = [], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[j + 1] == a[i]:
            j += 1
        out.append((i, j, int(a[i]))); i = j + 1
    return out

def clean(lv, max_gap, min_run, end_run=0):
    lv = lv.copy()
    r = runs(lv)
    for k in range(1, len(r) - 1):                            # short green gap between two traffic runs
        a, b, val = r[k]
        if val == 1 and b - a + 1 <= max_gap and r[k - 1][2] > 1 and r[k + 1][2] > 1:
            lv[a:b + 1] = max(r[k - 1][2], r[k + 1][2])
    for a, b, val in runs(lv):                                # tiny traffic runs = noise
        if val > 1 and b - a + 1 < min_run:
            lv[a:b + 1] = 1
    for a, b, val in runs(lv):                                # short run only at the end of a longer edge =
        if val > 1 and (a == 0 or b == len(lv) - 1) and b - a + 1 < end_run and len(lv) > 3 * end_run:
            lv[a:b + 1] = 1                                   # colour of the crossing road (short edges keep it)
    return lv

def segments(lv):
    """non-green parts as [from, to, level] with from/to as fraction of the line (0..1)"""
    n = len(lv) - 1
    return [[round(a / n, 4), round(b / n, 4), LEVELS[val]] for a, b, val in runs(lv) if val > 1 and b > a]



# ------------------------------------------------------------------ geometry of an edge in screenshot pixels
def line_geometry(G, a, b, d, T):
    """pixel polyline of an edge, running from node a to node b"""
    if "geometry" in d:
        g = d["geometry"]
        if isinstance(g, str):
            from shapely import wkt
            g = wkt.loads(g)
        lon, lat = np.asarray(g.xy)
    else:
        lon = np.array([G.nodes[a]["x"], G.nodes[b]["x"]]); lat = np.array([G.nodes[a]["y"], G.nodes[b]["y"]])
    p = ovi.apply(T, np.stack(ovi.to_world(lat, lon), 1))
    axy = ovi.apply(T, np.array(ovi.to_world(G.nodes[a]["y"], G.nodes[a]["x"]))[None])[0]
    if np.hypot(*(p[0] - axy)) > np.hypot(*(p[-1] - axy)):
        p = p[::-1]
    return p

def edge_start(u, v, d):
    """node where an undirected edge's fractions start (stored as from_node)"""
    f = d.get("from_node")
    if f is None:
        return u, v
    f = type(u)(f) if not isinstance(f, type(u)) else f
    return (u, v) if f == u else (v, u)

def reverse_segments(segs):
    return [[round(1 - float(b), 4), round(1 - float(a), 4), lv] for a, b, lv in reversed(segs)]

def as_segments(x):
    # osmnx turns "[...]" text back into a list when it loads a graphml; accept both
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    return x if isinstance(x, list) else json.loads(x)

def push_apart(lines, is_one_way, target=SPREAD_PX, max_push=MAX_PUSH_PX):
    """DRAWING ONLY: the two sides of a dual road are often ~3 px apart in OSM, so they touch when drawn.
    Move every point of a one-way line away from the nearest PARALLEL one-way line next to it until
    the two are `target` px apart (each side moves half, at most max_push px). The graph is not changed."""
    from scipy.spatial import cKDTree
    idx = [i for i, ow in enumerate(is_one_way) if ow]
    if len(idx) < 2:
        return lines
    dense, pts, lab, tang = {}, [], [], []
    for i in idx:
        xy, _ = sample(lines[i], 1.0)
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        dense[i] = (xy, t)
        pts.append(xy); lab.append(np.full(len(xy), i)); tang.append(t)
    pts, lab, tang = np.vstack(pts), np.concatenate(lab), np.vstack(tang)
    tree = cKDTree(pts)
    out = list(lines)
    for i in idx:
        xy, t = dense[i]
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        push = np.zeros(len(xy))
        dists, nbrs = tree.query(xy, k=12, distance_upper_bound=target)
        for r in range(len(xy)):
            best = None
            for dd, j in zip(dists[r], nbrs[r]):
                if j >= len(lab) or lab[j] == i:
                    continue
                if abs(tang[j] @ t[r]) < 0.8:
                    continue                                  # not parallel (a crossing road)
                rel = pts[j] - xy[r]
                side = rel @ n[r]                             # sideways distance to the other line
                if abs(side) < 0.5 or abs(rel @ t[r]) > abs(side):
                    continue                                  # it is ahead / behind (same carriageway), not beside
                if best is None or abs(side) < abs(best):
                    best = side
            if best is not None:
                push[r] = -np.sign(best) * min(max_push, (target - abs(best)) / 2)
        if push.any():
            k = np.ones(7) / 7                                # smooth so the line does not kink
            push = np.convolve(np.pad(push, 3, mode="edge"), k, mode="valid")
            out[i] = xy + n * push[:, None]
    return out

JOIN_PX = 8          # drawing only: lines bend back to their junction over their last 8 px

def join_at_junctions(polys, owner, blend=JOIN_PX):
    """after shifting, the ends of neighbouring lines no longer meet. Give every junction one point
    (average of the road centres arriving there) and bend each line smoothly into it."""
    ends, idx = {}, 0                                 # node -> list of road-centre end points
    spans = []
    for u, v, n in owner:
        ls = polys[idx:idx + n]
        cu = np.mean([q[0] for q in ls], axis=0); cv = np.mean([q[-1] for q in ls], axis=0)
        ends.setdefault(u, []).append(cu); ends.setdefault(v, []).append(cv)
        spans.append((idx, n, u, v, cu, cv)); idx += n
    target = {nd: np.mean(pts, axis=0) for nd, pts in ends.items()}
    out = list(polys)
    for idx, n, u, v, cu, cv in spans:
        du, dv = target[u] - cu, target[v] - cv
        if np.abs(du).max() < 0.05 and np.abs(dv).max() < 0.05:
            continue
        for i in range(idx, idx + n):
            xy, L = sample(polys[i], 1.0)
            if L == 0:
                continue
            t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
            b = min(blend, L)
            wu = np.clip(1 - t / b, 0, 1); wv = np.clip(1 - (L - t) / b, 0, 1)
            tot = wu + wv
            over = tot > 1                                # very short line: plain linear blend
            wu[over], wv[over] = wu[over] / tot[over], wv[over] / tot[over]
            out[i] = xy + wu[:, None] * du + wv[:, None] * dv
    return out

def segment_points(p, a, b):
    xy, _ = sample(p, 0.5)
    n = len(xy) - 1
    i, j = int(round(float(a) * n)), int(round(float(b) * n))
    return xy[i:j + 1] if j > i else None


# ------------------------------------------------------------------ directed graph
def is_one_way(d):
    return str(d.get("oneway", False)).lower() in ("true", "yes", "1")

def make_directed(G):
    """one edge per driving direction, each with its own traffic_segments (measured from its start node)"""
    D = nx.MultiDiGraph(**G.graph)
    D.add_nodes_from(G.nodes(data=True))
    skip = {"from_node", "traffic_left_segments", "traffic_right_segments", "left_direction", "right_direction",
            "half_gap_px", "centre_shift_px", "from", "to", "reversed"}
    for u, v, k, d in G.edges(keys=True, data=True):
        a, b = edge_start(u, v, d)
        base = {kk: vv for kk, vv in d.items() if kk not in skip}
        geom = d.get("geometry")
        left, right = as_segments(d.get("traffic_left_segments")), as_segments(d.get("traffic_right_segments"))
        def geo(x, y):
            if geom is None:
                return None
            pts = list(geom.coords)
            sx, sy = G.nodes[x]["x"], G.nodes[x]["y"]
            if (pts[0][0] - sx) ** 2 + (pts[0][1] - sy) ** 2 > (pts[-1][0] - sx) ** 2 + (pts[-1][1] - sy) ** 2:
                pts = pts[::-1]
            return LineString(pts)
        def add(x, y, segs):
            e = dict(base, traffic_segments=json.dumps(segs))
            g = geo(x, y)
            if g is not None:
                e["geometry"] = g
            D.add_edge(x, y, **e)
        if is_one_way(d):
            # one driving direction only: OSM's from -> to
            f = d.get("from")
            start = type(a)(f) if f is not None and not isinstance(f, type(a)) else f
            if start == b:
                add(b, a, reverse_segments(left))
            else:
                add(a, b, left)
        else:
            add(a, b, left)                                  # from_node -> other
            add(b, a, reverse_segments(right))               # other -> from_node
    return D


# ------------------------------------------------------------------ vectors for the viewers
def road_name(d):
    """the OSM name of an edge as plain text ('' if the road has no name)"""
    n = d.get("name")
    if isinstance(n, str) and n.startswith("["):              # list saved as text in graphml
        try: n = ast.literal_eval(n)
        except (ValueError, SyntaxError): pass
    if isinstance(n, (list, tuple)): n = " / ".join(map(str, n))
    return str(n).strip() if n else ""

def undirected_lines(G, T):
    """lines as drawn in the undirected viewer: one line per edge, two where Google shows two directions
    (placed on Google's lines, dual roads spread apart, all joined again at junctions)"""
    polys, segs, one_way, owner, names = [], [], [], [], []
    for u, v, k, d in G.edges(keys=True, data=True):
        a, b = edge_start(u, v, d)
        p = line_geometry(G, a, b, d, T)
        if int(d.get("n_lines", 1)) == 2:
            h, c = float(d.get("half_gap_px", 0)), float(d.get("centre_shift_px", 0))
            polys += [ovi.offset_line(p, c + h), ovi.offset_line(p, c - h)]
            segs += [as_segments(d.get("traffic_left_segments")), as_segments(d.get("traffic_right_segments"))]
            one_way += [False, False]
            names += [road_name(d)] * 2
            owner.append((a, b, 2))
        else:
            polys.append(ovi.offset_line(p, float(d.get("centre_shift_px", 0))))
            segs.append(as_segments(d.get("traffic_left_segments")))
            one_way.append(is_one_way(d))
            names.append(road_name(d))
            owner.append((a, b, 1))
    polys = push_apart(polys, one_way)
    return join_at_junctions(polys, owner), segs, names

def directed_lines(D, T):
    """lines as drawn in the directed viewer: exactly one line per directed edge; where both directions
    exist each is drawn slightly to its LEFT (Pakistan drives on the left)"""
    polys, segs, names = [], [], []
    for u, v, k, d in D.edges(keys=True, data=True):
        p = line_geometry(D, u, v, d, T)
        if D.has_edge(v, u):
            p = ovi.offset_line(p, DIRECTED_OFFSET_PX)        # + = left of the driving direction
        polys.append(p); segs.append(as_segments(d.get("traffic_segments"))); names.append(road_name(d))
    return polys, segs, names

def export_vector(polys, segs, names, shape, path, var):
    def flat(q):
        q = cv2.approxPolyDP(np.round(q * 4).astype(np.int32).reshape(-1, 1, 2), 1, False).reshape(-1, 2)
        return q.ravel().tolist()                             # integer coords in 1/4 px
    name_list = sorted(set(names))                            # road names, stored once
    index = {n: i for i, n in enumerate(name_list)}
    green, green_name = [], []
    traffic = {lv: [] for lv in LEVELS[2:]}
    traffic_name = {lv: [] for lv in LEVELS[2:]}              # name index of every traffic piece
    for p, sg, nm in zip(polys, segs, names):
        if len(p) >= 2:
            green.append(flat(p)); green_name.append(index[nm])
        for a, b, level in sg:
            q = segment_points(p, a, b)
            if q is not None and len(q) >= 2:
                traffic[level].append(flat(q)); traffic_name[level].append(index[nm])
    data = {"w": shape[1], "h": shape[0], "scale": 4, "names": name_list,
            "green": green, "green_name": green_name, "traffic": traffic, "traffic_name": traffic_name,
            "colors": COLOURS}
    with open(path, "w") as f:
        f.write(f"window.{var} = " + json.dumps(data, separators=(",", ":")) + ";\n")

# ------------------------------------------------------------------ map matching
MATCH_PX = 10        # a traffic pixel may attach to a line up to this far away ...
MATCH_COS = 0.85     # ... but only if the line runs in the same direction (within ~30 degrees)
SMALL_PX = 4         # tiny pieces (no reliable direction) attach only to a line this close

def match_traffic(lv_img, samples, road_line=None):
    """for every traffic pixel on the centre line of a red / yellow piece: find the closest graph line that
    runs in the same direction and mark that place on the line. Returns {line: {sample index: level}}"""
    from scipy.spatial import cKDTree
    from skimage.morphology import skeletonize
    pts, owner, idxs, tang = [], [], [], []
    for li, (xy, _) in enumerate(samples):
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        pts.append(xy); owner.append(np.full(len(xy), li)); idxs.append(np.arange(len(xy))); tang.append(t)
    pts, owner, idxs, tang = np.vstack(pts), np.concatenate(owner), np.concatenate(idxs), np.vstack(tang)
    line_tree = cKDTree(pts)

    # direction is taken from Google's WHOLE road line (green + yellow + red) around the point, so a tiny
    # yellow dash inside a long green line still knows which way the road runs
    traffic = lv_img > 0
    line = (road_line | traffic) if road_line is not None else traffic
    skel = skeletonize(line)
    lv_near = cv2.dilate(lv_img, np.ones((3, 3), np.uint8))            # level of the traffic pixel under the skeleton
    n, lab = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)
    sy, sx = np.nonzero(skel)
    sk_tree = cKDTree(np.stack([sx, sy], 1).astype(float))
    use = np.flatnonzero((lv_near[sy, sx] > 0) & (cv2.dilate(traffic.astype(np.uint8), np.ones((3, 3), np.uint8))[sy, sx] > 0))
    sp_all = np.stack([sx, sy], 1).astype(float)
    marks = {}
    for k in use:
        x, y = sp_all[k]
        comp = lab[sy[k], sx[k]]
        level = int(lv_near[sy[k], sx[k]])
        # direction of the road line here (its centre-line pixels within 6 px)
        d = None
        nb = [j for j in sk_tree.query_ball_point((x, y), 6) if lab[sy[j], sx[j]] == comp]
        if len(nb) >= 5:
            q = sp_all[nb] - sp_all[nb].mean(0)
            w, vecs = np.linalg.eigh(q.T @ q)
            if w[1] > 3 * max(w[0], 1e-9):                    # clearly one direction (not a junction)
                d = vecs[:, 1]
        cand = line_tree.query_ball_point((x, y), MATCH_PX if d is not None else SMALL_PX)
        if not cand:
            continue
        cand = np.array(cand)
        dist = np.linalg.norm(pts[cand] - (x, y), axis=1)
        if d is not None:
            ok = np.abs(tang[cand] @ d) >= MATCH_COS
            cand, dist = cand[ok], dist[ok]
            if not len(cand):
                continue
        j = cand[np.argmin(dist)]
        li, i0 = int(owner[j]), int(idxs[j])
        m = marks.setdefault(li, {})
        for i in (i0 - 1, i0, i0 + 1):
            if 0 <= i < len(samples[li][0]):
                m[i] = max(m.get(i, 1), level)
    return marks


# ------------------------------------------------------------------ main
def main():
    date = ovi.image_date(IMAGE)
    img = cv2.imread(IMAGE)
    H, W = img.shape[:2]
    T = np.array(json.load(open(os.path.join(OUT, "scores.json")))["transform_world_to_image"])
    G = ox.convert.to_undirected(ox.load_graphml(sorted(glob.glob(os.path.join(OUT, f"graph_all_{date}_*.graphml")))[-1]))
    G.graph["traffic_note"] = ("left = traffic going from_node -> other node, right = other node -> from_node; "
                               "fractions 0..1 measured from from_node; levels free/moderate/heavy/severe")
    edges = ovi.edge_world_lines(G)
    centre = [ovi.apply(T, e[4]) for e in edges]
    m_px = ovi.meters_per_px(T, ovi.ANCHOR_LATLON[0])
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges ({m_px:.2f} m/px)")

    # 1. one line or two direction lines per road
    one_way = [str(e[3].get("oneway", False)).lower() in ("true", "yes", "1") for e in edges]
    half, shift = ovi.lines_per_road(centre, img, one_way, [ovi.road_key(e[3]) for e in edges],
                                     [(e[0], e[1]) for e in edges], return_shift=True)
    print(f"  {int((half > 0).sum())} edges have two direction lines")

    # 2. all lines that will carry a colour: (edge index, side, polyline)
    lines = []
    for i, p in enumerate(centre):
        if half[i] > 0:
            lines += [(i, "left", ovi.offset_line(p, shift[i] + half[i])), (i, "right", ovi.offset_line(p, shift[i] - half[i]))]
        else:
            lines.append((i, "centre", ovi.offset_line(p, shift[i])))

    # 3. traffic pixels of the screenshot (only pieces lying on a graph line)
    line_px = np.zeros((H, W), np.uint8)
    for _, _, p in lines:
        cv2.polylines(line_px, [np.round(p).astype(np.int32)], False, 1, 1, cv2.LINE_8)
    road_dist = cv2.distanceTransform(1 - line_px, cv2.DIST_L2, 5)   # distance to nearest graph line
    lv_img = traffic_levels(img, road_dist)
    del road_dist, line_px

    # 4. map-match every traffic pixel to a graph line running in the SAME direction (like GPS map matching)
    samples = [sample(p) for _, _, p in lines]                  # every 1 px along every line
    marks = match_traffic(lv_img, samples, ovi.coloured_road_pixels(img))

    max_gap = max(1, int(MAX_GAP_M / m_px / STEP))
    min_run = max(1, int(MIN_RUN_M / m_px / STEP))
    per_edge = {}
    for li, (ei, side, p) in enumerate(lines):
        xy, L = samples[li]
        lv = np.ones(len(xy), np.uint8)                       # GREEN by default
        for idx, level in marks.get(li, {}).items():
            lv[idx] = max(lv[idx], level)
        lv = clean(lv, max_gap, min_run, int(END_RUN_PX / STEP))
        per_edge.setdefault(ei, {})[side] = (lv, L)

    # 5. write the attributes into the undirected graph
    for ei, (u, v, k, d, _) in enumerate(edges):
        e = G.edges[u, v, k]
        sides = per_edge[ei]
        e["from_node"] = u                                    # edge_world_lines runs every edge u -> v
        e["n_lines"] = 2 if half[ei] > 0 else 1
        e["half_gap_px"] = round(float(half[ei]), 2)
        e["centre_shift_px"] = round(float(shift[ei]), 2)
        if half[ei] > 0:                                      # Google shows one line per direction
            e["traffic_left_segments"] = json.dumps(segments(sides["left"][0]))
            e["traffic_right_segments"] = json.dumps(segments(sides["right"][0]))
        else:                                                 # one line for both directions: same colours
            e["traffic_left_segments"] = e["traffic_right_segments"] = json.dumps(segments(sides["centre"][0]))
        e["left_direction"], e["right_direction"] = f"{u}->{v}", f"{v}->{u}"

    upath = os.path.join(OUT, f"graph_undirected_{date}.graphml.gz")
    ox.save_graphml(G, upath)
    Gu = ox.load_graphml(upath)                              # everything below uses only the saved graphs
    D = make_directed(Gu)
    dpath = os.path.join(OUT, f"graph_directed_{date}.graphml.gz")
    ox.save_graphml(D, dpath)
    Gd = ox.load_graphml(dpath)

    # 6. vectors for the two viewers (drawn from the saved graphs only)
    export_vector(*undirected_lines(Gu, T), (H, W), os.path.join(OUT, f"lines_undirected_{date}.js"), "GRAPH_LINES")
    export_vector(*directed_lines(Gd, T), (H, W), os.path.join(OUT, f"lines_directed_{date}.js"), "GRAPH_LINES")

    coloured = sum(1 for _, _, d in Gd.edges(data=True) if as_segments(d.get("traffic_segments")))
    print(f"Undirected graph: {Gu.number_of_edges()} edges | directed graph: {Gd.number_of_edges()} edges, "
          f"{coloured} with yellow / red")
    print(f"Saved {os.path.basename(upath)}, {os.path.basename(dpath)}, lines_undirected_{date}.js, "
          f"lines_directed_{date}.js in ./{OUT}/")


if __name__ == "__main__":
    main()
