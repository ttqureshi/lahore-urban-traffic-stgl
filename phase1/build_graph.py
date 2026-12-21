"""
build_graph.py — Phase 1, step 1: build the FROZEN road-segment graph (done once, used for every image).

  1. rebuild the main-road OSM graph (identical to prototype/osm_check/graph_directed_2025-06-11_main.graphml.gz)
  2. drop road pieces Google does not draw a traffic line on (checked on several good screenshots)
  3. cut the remaining roads into segments of roughly 200-1000 m, one per driving direction
     (slip roads / junction stubs under 100 m are folded into the neighbouring segment)
  4. connect segment i -> segment j when traffic can drive from i into j
  5. save everything to phase1/output/graph/

Usage (from the project folder):
    python phase1/build_graph.py

Inputs (read only):
    prototype/osm_check/graph_all_2025-06-11_a4d967.graphml   raw OSM download from our first prototype (prototype/)
    prototype/osm_check/scores.json                           pixel alignment (world -> screenshot)
    sample_dataset/2025-06-11/<reference images>
"""
import os, sys, json, math, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox
import cv2
from shapely.geometry import LineString
from shapely.ops import substring

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import roadgraph as gl
import pixels as px

RAW_OSM = os.path.join(ROOT, "prototype", "osm_check", "graph_all_2025-06-11_a4d967.graphml")
FRIEND_MAIN = os.path.join(ROOT, "prototype", "osm_check", "graph_directed_2025-06-11_main.graphml.gz")
OUT = os.path.join(HERE, "output", "graph")

# good daytime / evening / night screenshots of the sample day (no failed tiles) used to decide coverage
REF_IMAGES = ["2025-06-11_14-11-15.png", "2025-06-11_16-07-24.png", "2025-06-11_18-15-48.png",
              "2025-06-11_19-52-20.png", "2025-06-11_22-01-26.png", "2025-06-11_23-54-13.png"]
REF_DIR = os.path.join(ROOT, "sample_dataset", "2025-06-11")

MIN_COVERAGE = 0.5      # keep a road piece if >= 50 % of its length lies on a Google traffic line (median over refs)
MIN_SEG_M = 200         # segments are grown along the same road until at least this long ...
MAX_SEG_M = 1000        # ... but not longer than this
SPLIT_PIECE_M = 500     # a single road piece longer than MAX_SEG_M is cut into ~500 m pieces
ABSORB_M = 100         # segments shorter than this (slip roads, junction stubs) are folded into a neighbour
STRAIGHT_DEG = 35       # "same road continues" = next piece turns by less than this, same road class


# ------------------------------------------------------------------ 1-2. main roads Google actually draws
def coverage_per_edge(G, T):
    """for every directed edge: median (over reference images) share of its length on a Google traffic line"""
    lines = {e: px.edge_pixels(G, *e, T) for e in G.edges(keys=True)}
    cov = {e: [] for e in lines}
    for name in REF_IMAGES:
        img = cv2.imread(os.path.join(REF_DIR, name))
        assert px.failed_tile_mask(img).mean() == 0, f"{name} has failed tiles; pick another reference"
        dist = cv2.distanceTransform((~px.coloured_line_pixels(img)).astype(np.uint8), cv2.DIST_L2, 5)
        for e, p in lines.items():
            cov[e].append(px.share_near(p, dist, px.LINE_TOL_PX))
        print(f"  coverage measured on {name}")
    return {e: float(np.median(v)) for e, v in cov.items()}


# ------------------------------------------------------------------ 3. segments
def heading(coords, at_end):
    """compass direction (radians) of the first / last ~30 m of a lon/lat polyline"""
    c = np.asarray(coords)
    if at_end:
        c = c[::-1]
    lat0 = math.radians(c[0, 1])
    xy = np.c_[(c[:, 0] - c[0, 0]) * 111320 * math.cos(lat0), (c[:, 1] - c[0, 1]) * 110540]
    d = np.hypot(*xy.T)
    j = min(np.searchsorted(d, 30), len(c) - 1)
    v = xy[j] if not at_end else -xy[j]
    return math.atan2(v[1], v[0])


def turn(a, b):
    return abs((math.degrees(a - b) + 180) % 360 - 180)


def straight_links(G):
    """pair every edge with the piece of the SAME road that continues straight on (both ways must agree)"""
    geo = {e: gl.geometry(G, *e[:2], G.edges[e]) for e in G.edges(keys=True)}
    head_out = {e: heading(g.coords, False) for e, g in geo.items()}
    head_in = {e: heading(g.coords, True) for e, g in geo.items()}
    rt = {e: G.edges[e]["road_type"] for e in geo}

    def best(cands, ref, own):
        cands = [(turn(ref, h), c) for c, h in cands if rt[c] == rt[own]]
        cands = [x for x in cands if x[0] < STRAIGHT_DEG]
        return min(cands)[1] if cands else None

    succ, pred = {}, {}
    for e in geo:
        u, v, _ = e
        succ[e] = best([((v, w, k), head_out[(v, w, k)]) for _, w, k in G.out_edges(v, keys=True) if w != u], head_in[e], e)
        pred[e] = best([((w, u, k), head_in[(w, u, k)]) for w, _, k in G.in_edges(u, keys=True) if w != v], head_out[e], e)
    nxt = {e: s for e, s in succ.items() if s is not None and pred.get(s) == e}
    return nxt, geo


def chains(G, nxt):
    """maximal runs of edges along the same road (rings such as roundabouts are cut at an arbitrary edge)"""
    prv = {s: e for e, s in nxt.items()}
    seen, out = set(), []
    starts = [e for e in G.edges(keys=True) if e not in prv] + list(G.edges(keys=True))
    for e in starts:
        if e in seen:
            continue
        run = []
        while e is not None and e not in seen:
            run.append(e); seen.add(e); e = nxt.get(e)
        out.append(run)
    return out


def make_segments(G, run, geo):
    """cut one run of edges into segments; each segment = list of parts (edge, frac_from, frac_to, metres)"""
    parts = []
    for e in run:
        L = float(G.edges[e]["length"])
        n = max(1, round(L / SPLIT_PIECE_M)) if L > MAX_SEG_M else 1
        parts += [(e, i / n, (i + 1) / n, L / n) for i in range(n)]
    segs, cur, tot = [], [], 0.0
    for p in parts:
        if cur and tot >= MIN_SEG_M and tot + p[3] > MAX_SEG_M:
            segs.append(cur); cur, tot = [], 0.0
        if cur and tot >= MIN_SEG_M:                    # long enough: close at this junction
            segs.append(cur); cur, tot = [], 0.0
        cur.append(p); tot += p[3]
    if cur:
        if segs and tot < MIN_SEG_M and sum(q[3] for q in segs[-1]) + tot <= MAX_SEG_M:
            segs[-1] += cur                             # short tail joins the previous segment
        else:
            segs.append(cur)
    return segs


def end_point(part, at_end):
    (u, v, k), f0, f1, _ = part
    f = f1 if at_end else f0
    if f == 0:
        return str(u)
    if f == 1:
        return str(v)
    return f"{u}-{v}-{k}@{f:.3f}"                      # point inside a long road piece we cut


def segment_path_nodes(seg):
    """all points a segment passes, in order (start, junctions on the way, end)"""
    nodes = [end_point(seg[0], False)]
    for p in seg:
        nodes.append(end_point(p, True))
    return nodes


def seg_len(seg):
    return sum(p[3] for p in seg)


def absorb_short(segs, H):
    """fold segments shorter than ABSORB_M (slip roads, junction stubs) into the segment that drives into
    them (or, if none, the one they drive into). Prefers a neighbour of the same road class; never U-turns."""
    segs = [list(s) for s in segs]
    alive = set(range(len(segs)))
    def pieces(s):
        return {(u, v, round(H.edges[(u, v, k)]["length"], 1)) for (u, v, k), *_ in s}
    changed = True
    while changed:
        changed = False
        ends, starts = {}, {}
        for i in alive:
            ends.setdefault(end_point(segs[i][-1], True), []).append(i)
            starts.setdefault(end_point(segs[i][0], False), []).append(i)
        for i in sorted(alive, key=lambda i: seg_len(segs[i])):
            if i not in alive or seg_len(segs[i]) >= ABSORB_M:
                continue
            rt = H.edges[segs[i][0][0]]["road_type"]
            mine = pieces(segs[i]); mine_rev = {(v, u, L) for u, v, L in mine}
            def ok(j):
                return j != i and j in alive and not (pieces(segs[j]) & mine_rev) \
                       and seg_len(segs[j]) + seg_len(segs[i]) <= MAX_SEG_M + ABSORB_M
            preds = [j for j in ends.get(end_point(segs[i][0], False), []) if ok(j)]
            succs = [j for j in starts.get(end_point(segs[i][-1], True), []) if ok(j)]
            rank = lambda j: (H.edges[segs[j][0][0]]["road_type"] != rt, seg_len(segs[j]))
            if preds:
                j = min(preds, key=rank); segs[j] = segs[j] + segs[i]
            elif succs:
                j = min(succs, key=rank); segs[j] = segs[i] + segs[j]
            else:
                continue
            alive.discard(i); changed = True
            break                                        # indexes changed: rebuild ends/starts
    return [segs[i] for i in sorted(alive)]


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    T = px.load_transform()

    print("1. rebuilding the main-road graph from the raw OSM download ...")
    raw = ox.load_graphml(RAW_OSM)
    G = gl.build_main_graph(raw)
    friend = ox.load_graphml(FRIEND_MAIN)
    same = set(G.nodes) == set(friend.nodes) and sorted((u, v) for u, v in G.edges()) == sorted((u, v) for u, v in friend.edges())
    print(f"   {G.number_of_nodes()} nodes, {G.number_of_edges()} directed edges; identical to our first prototype's _main: {same}")
    assert same, "rebuilt graph differs from graph_directed_2025-06-11_main.graphml.gz"
    ox.save_graphml(G, os.path.join(OUT, "osm_main_roads.graphml"))
    del raw, friend

    print("2. measuring which road pieces Google draws a traffic line on ...")
    cov = coverage_per_edge(G, T)
    nx.set_edge_attributes(G, cov, "google_coverage")
    keep = [e for e, c in cov.items() if c >= MIN_COVERAGE]
    H = G.edge_subgraph(keep).copy()
    big = max(nx.weakly_connected_components(H), key=len)
    H = H.subgraph(big).copy()
    km = lambda g: sum(d["length"] for *_, d in g.edges(data=True)) / 1000
    print(f"   kept {H.number_of_edges()} / {G.number_of_edges()} directed edges ({km(H):.0f} / {km(G):.0f} km); "
          f"largest connected part only")

    print("3. cutting roads into segments ...")
    nxt, geo = straight_links(H)
    segs = []
    for run in chains(H, nxt):
        segs += make_segments(H, run, geo)
    n0 = len(segs)
    segs = absorb_short(segs, H)
    print(f"   {n0} directed segments along roads, {len(segs)} after folding in pieces < {ABSORB_M} m")

    rows, part_rows, geoms = [], [], []
    for sid, seg in enumerate(segs):
        coords = []
        for order, ((u, v, k), f0, f1, L) in enumerate(seg):
            g = geo[(u, v, k)]
            sub = substring(g, f0, f1, normalized=True) if (f0, f1) != (0, 1) else g
            c = list(sub.coords)
            coords += c if not coords else c[1:]
            part_rows.append(dict(seg_id=sid, part=order, u=u, v=v, key=k, frac_from=f0, frac_to=f1, length_m=L))
        d0 = [H.edges[p[0]] for p in seg]
        first = d0[0]
        def pick(key):
            vals = []
            for d in d0:
                for x in gl.as_list(d.get(key)):
                    if x is not None and str(x) != "nan" and x not in vals:
                        vals.append(x)
            return ";".join(map(str, vals)) if vals else None
        rows.append(dict(
            seg_id=sid,
            start_node=end_point(seg[0], False), end_node=end_point(seg[-1], True),
            name=pick("name"), road_type=first["road_type"], highway=pick("highway"),
            oneway=str(first.get("oneway")).lower() in ("true", "1", "yes"),
            lanes=pick("lanes"), maxspeed=pick("maxspeed"), ref=pick("ref"),
            bridge=pick("bridge") is not None, tunnel=pick("tunnel") is not None,
            length_m=round(sum(p[3] for p in seg), 1), n_parts=len(seg),
            google_coverage=round(float(np.average([H.edges[p[0]]["google_coverage"] for p in seg],
                                                   weights=[p[3] for p in seg])), 3),
            osmid=pick("osmid"),
        ))
        geoms.append(LineString(coords))
    segments = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
    mid = segments.geometry.interpolate(0.5, normalized=True)
    segments["mid_lon"], segments["mid_lat"] = mid.x.round(6), mid.y.round(6)
    parts = pd.DataFrame(part_rows)

    print("4. connecting segments (traffic can drive from i into j) ...")
    # a segment can be entered at its start or at a junction along it, and left at a junction along it or its end
    enter, leave = {}, {}
    for sid, seg in enumerate(segs):
        path = segment_path_nodes(seg)
        for n in path[:-1]:
            enter.setdefault(n, []).append(sid)
        for n in path[1:]:
            leave.setdefault(n, []).append(sid)
    fwd = {sid: {(u, v, round(H.edges[(u, v, k)]["length"], 1)) for (u, v, k), *_ in seg} for sid, seg in enumerate(segs)}
    rev = {sid: {(v, u, L) for u, v, L in f} for sid, f in fwd.items()}
    def uturn(i, j):
        # j drives back along a road piece that i used (the other direction of a two-way road)
        return bool(rev[i] & fwd[j])
    src, dst, via = [], [], []
    for n, outs in leave.items():
        for i in outs:
            for j in enter.get(n, []):
                if i != j and not uturn(i, j):
                    src.append(i); dst.append(j); via.append(n)
    adj = pd.DataFrame(dict(src=src, dst=dst, via_node=via)).drop_duplicates(["src", "dst"]).reset_index(drop=True)
    L = segments.set_index("seg_id")["length_m"]
    adj["dist_m"] = ((L[adj.src].values + L[adj.dst].values) / 2).round(1)   # midpoint-to-midpoint along the road
    print(f"   {len(adj)} connections")

    # directed edge -> which part of which segment (so traffic on OSM edges can be added up per segment)
    D = nx.DiGraph(); D.add_nodes_from(range(len(segs))); D.add_edges_from(zip(adj.src, adj.dst))
    comps = sorted((len(c) for c in nx.strongly_connected_components(D)), reverse=True)
    print(f"   segment graph: {len(comps)} strongly connected parts, largest {comps[0]} of {len(segs)}")

    segments.to_file(os.path.join(OUT, "segments.gpkg"), driver="GPKG")
    segments.drop(columns="geometry").assign(geometry_wkt=segments.geometry.to_wkt()).to_parquet(os.path.join(OUT, "segments.parquet"))
    parts.to_parquet(os.path.join(OUT, "segment_parts.parquet"))
    adj.to_parquet(os.path.join(OUT, "adjacency.parquet"))
    np.save(os.path.join(OUT, "edge_index.npy"), np.vstack([adj.src.values, adj.dst.values]).astype(np.int64))
    ox.save_graphml(H, os.path.join(OUT, "osm_main_roads_covered.graphml"))
    json.dump(dict(transform_world_to_image=T.tolist(), zoom=px.ZOOM, image_size=[6800, 7600],
                   source="prototype/osm_check/scores.json (frozen copy)"),
              open(os.path.join(OUT, "alignment.json"), "w"), indent=2)
    summary = dict(osm_main_nodes=G.number_of_nodes(), osm_main_edges=G.number_of_edges(),
                   covered_edges=H.number_of_edges(), segments=len(segs), connections=len(adj),
                   seg_length_m=segments.length_m.describe().round(1).to_dict(),
                   largest_strong_component=comps[0], settings=dict(MIN_COVERAGE=MIN_COVERAGE, MIN_SEG_M=MIN_SEG_M,
                   MAX_SEG_M=MAX_SEG_M, ABSORB_M=ABSORB_M, SPLIT_PIECE_M=SPLIT_PIECE_M, STRAIGHT_DEG=STRAIGHT_DEG, REF_IMAGES=REF_IMAGES))
    json.dump(summary, open(os.path.join(OUT, "build_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
