"""
fast_read.py — faster, lower-memory versions of the screenshot functions of our first prototype (prototype/).

Same rules and thresholds as prototype/graph_traffic.py (traffic_mask, traffic_levels, match_traffic) and
phase1/pixels.py (failed_tile_mask, coloured_line_pixels). What changed is only HOW they are computed:
  * the screenshot is converted to HSV once and every mask is made from that one HSV image, in uint8
    (the old code made int64 copies of H, S and V twice: ~2.5 GB for one screenshot);
  * skeletons are computed only where they are needed (small crops), not on the whole 7600 x 6800 image.
    Thinning only looks at a pixel's 3x3 neighbours, so the skeleton of a piece inside a crop that holds the
    whole piece is the same as on the full image;
  * the KD-tree of all drawing-line points is built once per process (see LineIndex), not once per image.
"""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

import pixels as px

# thresholds copied from prototype/graph_traffic.py and prototype/osm_vs_image.py (do not change one without the other)
ROAD_SNAP_PX = 8
MATCH_PX, MATCH_COS, SMALL_PX = 10, 0.85, 4
TILE = 256          # match_traffic: skeleton of the road line is computed per 256 px tile that has traffic ...
MARGIN = 24         # ... with this much context around it, so the tile edge does not change the skeleton


def hsv_masks(img):
    """All colour masks from ONE HSV conversion (same thresholds as the old code)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_warm = (h <= 35) | (h >= 165)
    warm = hue_warm & (s > 150) & (v > 110)                       # traffic_mask / coloured_road_pixels
    teal = (h >= 68) & (h <= 100) & (s > 150) & (v > 130)
    moderate_hue = (h >= 12) & (h <= 35)
    return dict(warm=warm, teal=teal, line=warm | teal, moderate_hue=moderate_hue, v=v)


def failed_tile_mask(img):
    """pixels.failed_tile_mask, with the colour test done by cv2.inRange (identical result, much faster)"""
    lo = np.array(px.BLANK_BGR, np.int16) - 2
    b = cv2.inRange(img, lo.clip(0, 255).astype(np.uint8), (lo + 4).clip(0, 255).astype(np.uint8))
    if cv2.countNonZero(b) < 256 * 256 // 2:
        return np.zeros(img.shape[:2], bool)
    b = cv2.morphologyEx((b > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 256 * 256
    return cv2.dilate(keep[lab].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def traffic_mask(m, near_road):
    """graph_traffic.traffic_mask. near_road = True within ROAD_SNAP_PX of a drawing line.
    Only pieces that touch near_road can pass the old ">= 60 % on a road" test, so only those are skeletonised,
    each in its own bounding box."""
    warm = m["warm"].astype(np.uint8)
    thick = cv2.dilate(cv2.morphologyEx(warm, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), np.ones((7, 7), np.uint8))
    warm[thick > 0] = 0                                           # drop filled areas (hospital polygons, icons)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(warm, 8)
    area = stats[:, cv2.CC_STAT_AREA]
    touches = np.bincount(lab[near_road & (warm > 0)], minlength=n) > 0
    touches[0] = False
    teal_near = cv2.dilate(m["teal"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    touches_line = np.bincount(lab[teal_near & (lab > 0)], minlength=n) > 0

    keep = np.zeros(n, bool)
    for i in np.flatnonzero(touches & (area >= 3)):
        x, y, w, hh = stats[i, :4]
        piece = lab[y:y + hh, x:x + w] == i
        sk = skeletonize(np.pad(piece, 1))[1:-1, 1:-1]            # 1 px pad = same as on the full image
        skel_len = int(sk.sum())
        on_road = (sk & near_road[y:y + hh, x:x + w]).sum() / max(skel_len, 1)
        if on_road < 0.6:
            continue
        if area[i] >= 40:
            keep[i] = area[i] / max(skel_len, 1) <= 9             # main-road traffic lines are 4-7 px wide
        else:
            ys, xs = np.nonzero(piece)
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            elongated = max(rw, rh) / max(min(rw, rh), 1) >= 2.5 and min(rw, rh) <= 9
            keep[i] = (area[i] >= 8 and elongated) or (touches_line[i] and min(rw, rh) <= 7)
    return keep[lab]


def traffic_levels(m, near_road, severe_v):
    """0 = none, 2 = yellow/orange, 3 = red, 4 = dark red. Hue rule as graph_traffic.traffic_levels; red is
    split on the line core (see extract_traffic.traffic_levels for why)."""
    t = traffic_mask(m, near_road)
    lv = np.zeros(t.shape, np.uint8)
    lv[t & m["moderate_hue"]] = 2
    red = t & ~m["moderate_hue"]
    v_core = cv2.dilate(np.where(red, m["v"], 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    lv[red & (v_core >= severe_v)] = 3
    lv[red & (v_core < severe_v)] = 4
    return lv


class LineIndex:
    """KD-tree over every sample of every drawing line, with each sample's line, position and direction.
    Built once per process (the old match_traffic rebuilt it for every image)."""
    def __init__(self, samples):
        pts, owner, idxs, tang = [], [], [], []
        for li, (xy, _) in enumerate(samples):
            t = np.gradient(xy, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            pts.append(xy); owner.append(np.full(len(xy), li)); idxs.append(np.arange(len(xy))); tang.append(t)
        self.pts, self.owner = np.vstack(pts), np.concatenate(owner)
        self.idxs, self.tang = np.concatenate(idxs), np.vstack(tang)
        self.n = [len(xy) for xy, _ in samples]
        self.tree = cKDTree(self.pts)


def local_skeleton(line_mask, traffic):
    """skeleton of Google's road line, computed only in tiles that contain traffic (plus MARGIN of context)"""
    H, W = line_mask.shape
    skel = np.zeros((H, W), bool)
    for y0 in range(0, H, TILE):
        for x0 in range(0, W, TILE):
            if not traffic[y0:y0 + TILE, x0:x0 + TILE].any():
                continue
            ya, xa = max(0, y0 - MARGIN), max(0, x0 - MARGIN)
            yb, xb = min(H, y0 + TILE + MARGIN), min(W, x0 + TILE + MARGIN)
            sk = skeletonize(line_mask[ya:yb, xa:xb])
            skel[y0:y0 + TILE, x0:x0 + TILE] = sk[y0 - ya:y0 - ya + TILE, x0 - xa:x0 - xa + TILE]
    return skel


def match_traffic(lv_img, line_mask, L):
    """graph_traffic.match_traffic (same steps and thresholds), using the prebuilt LineIndex L and a skeleton
    computed only around traffic. Returns {line: {sample index: level}}."""
    traffic = lv_img > 0
    line = line_mask | traffic
    skel = local_skeleton(line, traffic)
    lv_near = cv2.dilate(lv_img, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)
    sy, sx = np.nonzero(skel)
    sp_all = np.stack([sx, sy], 1).astype(float)
    sk_tree = cKDTree(sp_all)
    traffic_near = cv2.dilate(traffic.astype(np.uint8), np.ones((3, 3), np.uint8))
    use = np.flatnonzero((lv_near[sy, sx] > 0) & (traffic_near[sy, sx] > 0))
    sk_lab = lab[sy, sx]
    marks = {}
    for k in use:
        x, y = sp_all[k]
        comp = sk_lab[k]
        level = int(lv_near[sy[k], sx[k]])
        d = None                                                 # direction of the road line here
        nb = [j for j in sk_tree.query_ball_point((x, y), 6) if sk_lab[j] == comp]
        if len(nb) >= 5:
            q = sp_all[nb] - sp_all[nb].mean(0)
            w, vecs = np.linalg.eigh(q.T @ q)
            if w[1] > 3 * max(w[0], 1e-9):                      # clearly one direction (not a junction)
                d = vecs[:, 1]
        cand = L.tree.query_ball_point((x, y), MATCH_PX if d is not None else SMALL_PX)
        if not cand:
            continue
        cand = np.array(cand)
        dist = np.linalg.norm(L.pts[cand] - (x, y), axis=1)
        if d is not None:
            ok = np.abs(L.tang[cand] @ d) >= MATCH_COS
            cand, dist = cand[ok], dist[ok]
            if not len(cand):
                continue
        j = cand[np.argmin(dist)]
        li, i0 = int(L.owner[j]), int(L.idxs[j])
        mk = marks.setdefault(li, {})
        for i in (i0 - 1, i0, i0 + 1):
            if 0 <= i < L.n[li]:
                mk[i] = max(mk.get(i, 1), level)
    return marks
