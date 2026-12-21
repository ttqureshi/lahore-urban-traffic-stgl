"""
roadgraph.py — shared helpers for the Phase 1 graph build.

Rebuilds our first prototype's "main roads" graph (graph_directed_<date>_main.graphml.gz),
whose generating script was not kept in prototype/:
  1. keep OSM edges whose highway class is motorway / trunk / primary / secondary / tertiary (or their _link)
  2. keep the largest strongly connected component (every segment reachable from every other)
  3. merge chains through "pass-through" nodes (nodes that only joined a removed side street),
     but never across a change of road class (e.g. tertiary -> secondary) or of one-way status
"""
import networkx as nx
from shapely.geometry import LineString
from shapely import wkt

MAIN_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary"]     # rank order: best first
RANK = {t: i for i, t in enumerate(MAIN_TYPES)}


def as_list(x):
    return x if isinstance(x, list) else [x]


def road_type(highway):
    """best main class among an edge's highway tags ('primary_link' counts as 'primary')"""
    cls = [str(h).replace("_link", "") for h in as_list(highway)]
    cls = [c for c in cls if c in RANK]
    return min(cls, key=RANK.get) if cls else None


def geometry(G, u, v, d):
    g = d.get("geometry")
    if g is None:
        return LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
    g = wkt.loads(g) if isinstance(g, str) else g
    c = list(g.coords)
    ux, uy = G.nodes[u]["x"], G.nodes[u]["y"]
    if (c[0][0] - ux) ** 2 + (c[0][1] - uy) ** 2 > (c[-1][0] - ux) ** 2 + (c[-1][1] - uy) ** 2:
        c = c[::-1]                                                  # orient u -> v
    return LineString(c)


def is_pass_through(G, n):
    """osmnx's rule: a node is not a real junction if traffic can only go straight through it"""
    preds = [p for p in G.predecessors(n) if p != n]
    succs = [s for s in G.successors(n) if s != n]
    if G.has_edge(n, n):
        return False
    types = {road_type(d.get("highway")) for *_, d in G.in_edges(n, data=True)} |             {road_type(d.get("highway")) for *_, d in G.out_edges(n, data=True)}
    if len(types) > 1:                                               # road class changes here: keep the node
        return False
    ow = {str(d.get("oneway")) for *_, d in G.in_edges(n, data=True)} |          {str(d.get("oneway")) for *_, d in G.out_edges(n, data=True)}
    if len(ow) > 1:                                                  # one-way / two-way changes here: keep it
        return False
    if G.in_degree(n) == 1 and G.out_degree(n) == 1:                 # one-way chain
        return preds[0] != succs[0]
    if G.in_degree(n) == 2 and G.out_degree(n) == 2:                 # two-way chain
        return set(preds) == set(succs) and len(set(preds)) == 2
    return False


def merge_chains(G):
    """merge edges through pass-through nodes, concatenating geometry and summing length"""
    keep = {n for n in G.nodes if not is_pass_through(G, n)}
    H = nx.MultiDiGraph(**G.graph)
    H.add_nodes_from((n, G.nodes[n]) for n in keep)
    for u in keep:
        for _, v, k, d in G.out_edges(u, keys=True, data=True):
            path, edges = [u, v], [(u, v, k, d)]
            while path[-1] not in keep:
                n, prev = path[-1], path[-2]
                nxt = [(a, b, kk, dd) for a, b, kk, dd in G.out_edges(n, keys=True, data=True) if b != prev]
                if not nxt:                                          # dead-end loop of pass-through nodes
                    break
                edges.append(nxt[0]); path.append(nxt[0][1])
                if path[-1] == u:
                    break
            if path[-1] not in keep:
                continue
            coords = []
            for a, b, kk, dd in edges:
                c = list(geometry(G, a, b, dd).coords)
                coords += c if not coords else c[1:]
            attrs = {}
            for key in set().union(*(dd.keys() for *_, dd in edges)) - {"geometry", "length"}:
                vals = []
                for *_, dd in edges:
                    for x in as_list(dd.get(key)):
                        if x is not None and x not in vals:
                            vals.append(x)
                if vals:
                    attrs[key] = vals[0] if len(vals) == 1 else vals
            attrs["length"] = sum(float(dd["length"]) for *_, dd in edges)
            attrs["geometry"] = LineString(coords)
            H.add_edge(u, path[-1], **attrs)
    return H


def build_main_graph(G_all):
    """G_all: the raw OSM MultiDiGraph (graph_all_<date>_<tag>.graphml). Returns the main-road graph."""
    H = G_all.edge_subgraph([(u, v, k) for u, v, k, d in G_all.edges(keys=True, data=True)
                             if road_type(d.get("highway")) is not None]).copy()
    H = H.subgraph(max(nx.strongly_connected_components(H), key=len)).copy()
    H = merge_chains(H)
    for u, v, k, d in H.edges(keys=True, data=True):
        d["road_type"] = road_type(d.get("highway"))
    H.graph["road_types"] = ",".join(MAIN_TYPES)
    return H
