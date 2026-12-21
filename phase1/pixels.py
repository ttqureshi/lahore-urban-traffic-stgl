"""
pixels.py — screenshot helpers shared by the Phase 1 scripts.

Colour rules are from our first prototype (prototype/osm_vs_image.py, prototype/graph_traffic.py);
this file adds detection of map tiles that failed to load.
"""
import os, json
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ZOOM = 15
LINE_TOL_PX = 6                       # a road point "is on a Google line" within 6 px (~25 m)
BLANK_BGR = (223, 227, 229)           # colour of a map tile that failed to load (light grey)


def load_transform():
    frozen = os.path.join(HERE, "output", "graph", "alignment.json")
    # LAHORE_GRAPH_DIR (set by extract_runs.configure for phase1/output2) points to another copy of the frozen graph
    if os.environ.get("LAHORE_GRAPH_DIR"):
        frozen = os.path.join(os.environ["LAHORE_GRAPH_DIR"], "alignment.json")
        assert os.path.exists(frozen), f"alignment.json missing in {os.environ['LAHORE_GRAPH_DIR']}"
    src = frozen if os.path.exists(frozen) else os.path.join(ROOT, "prototype", "osm_check", "scores.json")
    return np.array(json.load(open(src))["transform_world_to_image"], float)


def to_world(lat, lon, zoom=ZOOM):
    n = 256 * 2 ** zoom
    lat = np.radians(np.clip(lat, -85, 85))
    return (np.asarray(lon) + 180) / 360 * n, (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n


def lonlat_to_px(coords, T):
    c = np.asarray(coords, float)
    x, y = to_world(c[:, 1], c[:, 0])
    return np.stack([x, y], 1) @ T[:2, :2].T + T[:2, 2]


def resample(p, step=2.0):
    """points every `step` px along a pixel polyline (and the cumulative fraction 0..1 of each)"""
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    L = seg.sum()
    n = max(2, int(L / step) + 1)
    cum = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, L, n)
    return np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], 1), t / max(L, 1e-9)


def edge_pixels(G, u, v, k, T, step=2.0):
    import roadgraph as gl
    return resample(lonlat_to_px(gl.geometry(G, u, v, G.edges[u, v, k]).coords, T), step)[0]


def share_near(p, dist, tol):
    """share of polyline points within `tol` px of a mask (dist = distance transform to that mask)"""
    q = np.round(p).astype(int)
    H, W = dist.shape
    ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
    if not ok.any():
        return 0.0
    near = np.zeros(len(q), bool)
    near[ok] = dist[q[ok, 1], q[ok, 0]] <= tol
    return float(near.mean())


def coloured_line_pixels(img):
    """every Google traffic-line pixel: teal/green or yellow/orange/red (thresholds from our first prototype, prototype/)"""
    hsv = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    teal = (h >= 68) & (h <= 100) & (s > 150) & (v > 130)
    warm = ((h <= 35) | (h >= 165)) & (s > 150) & (v > 110)
    return teal | warm


def failed_tile_mask(img):
    """True where map tiles did not load. The blank area is one flat grey with small watermark text on it,
    so we take the grey, close the text holes, and keep only big blobs (>= one 256 px tile)."""
    b = np.all(np.abs(img[..., :3].astype(np.int16) - np.array(BLANK_BGR, np.int16)) <= 2, axis=2).astype(np.uint8)
    if b.sum() < 256 * 256 // 2:
        return np.zeros(b.shape, bool)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 256 * 256
    m = keep[lab]
    return cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0     # roads at the edge of a hole too
