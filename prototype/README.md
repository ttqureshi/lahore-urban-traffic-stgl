# prototype/

Our first prototype (written by our team): it downloads Lahore's road network from OpenStreetMap, aligns it with
the screenshots and reads the traffic colours along each road. The pipeline in `phase1/` builds on it:

- `graph_traffic.py`, `osm_vs_image.py`: colour thresholds, map matching and run cleaning; `phase1/extract_traffic.py`
  imports both, `phase1/fast_read.py` and `phase1/pixels.py` use the same rules.
- `osm_check/scores.json`: the alignment (world -> screenshot pixels) used when the frozen graph is rebuilt.
- `osm_check/graph_*_main.graphml.gz`: the main-road graph; `phase1/build_graph.py` checks that it rebuilds it exactly.
- `viewer_*.html`, `main.ipynb`: small viewers used while developing.

Not in git (too large): `osm_check/graph_all_2025-06-11_a4d967.graphml` (103 MB, the raw OSM download that
`phase1/build_graph.py` reads; re-create it with `osm_vs_image.py`), the other `graphml.gz` / `lines_*.js` files,
and a sample screenshot.
