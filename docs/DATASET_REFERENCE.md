# Lahore Urban Traffic Dataset: full reference

*Project: "Lahore Urban Traffic: Spatiotemporal Graph Learning". Team: Muhammad Tayyab Tahir Qureshi, Rifa Salman and Muhammad Ahmad.*
*Last updated on 2026-12-19. The dataset is the folder `phase1/output2/`, built on 2026-12-09 (9,476 screenshots, 0 errors, all checks passed). Every number, path and column name below was checked against the real files in `output2`.*

**Start with [DATASET_GUIDE.md](DATASET_GUIDE.md).** It is the short guide (about 20 minutes) and is enough to understand the dataset and start modelling. This file is the **full reference**: every example row, every exception list, the internal helper files, the full build and troubleshooting instructions, provenance, and credits. Look things up here when you need the detail.

---

## Table of contents

0. [The dataset in one minute](#0-the-dataset-in-one-minute)
1. [Glossary in plain words](#1-glossary-in-plain-words)
2. [The big picture: from screenshot to model input](#2-the-big-picture-from-screenshot-to-model-input)
3. [Folder layout](#3-folder-layout)
4. [Every table and file, one by one](#4-every-table-and-file-one-by-one)
   - 4.1 [graph/segments.parquet (and segments.gpkg)](#41-graphsegmentsparquet-and-segmentsgpkg): the road list
   - 4.2 [graph/adjacency.parquet](#42-graphadjacencyparquet): the connections
   - 4.3 [graph/edge_index.npy](#43-graphedge_indexnpy)
   - 4.4 [graph/segment_parts.parquet](#44-graphsegment_partsparquet): which OSM pieces make up a segment
   - 4.5 [graph/segments_static.parquet](#45-graphsegments_staticparquet): direction and "inside the picture"
   - 4.6 [graph/edges_static.parquet and lines_static.parquet](#46-graphedges_staticparquet-and-lines_staticparquet-internal-helpers)
   - 4.7 [graph/alignment.json, build_summary.json, *.graphml](#47-graphalignmentjson-build_summaryjson-and-the-graphml-files)
   - 4.8 [traffic/traffic_&lt;day&gt;.parquet and the per-image files](#48-traffictraffic_dayparquet-and-the-per-image-files): the traffic readings (shares)
   - 4.9 [traffic/timestamps.parquet](#49-traffictimestampsparquet): one row per screenshot
   - 4.10 [external/openaq/](#410-externalopenaq-pm25-air-pollution): PM2.5 air pollution
   - 4.11 [The check and log files](#411-the-check-and-log-files): did the build work?
   - 4.12 [clean/: the clean index](#412-clean-the-clean-index-screenshot-and-segment-flags): which screenshots and segments to leave out
   - 4.13 [external/weather/](#413-externalweather-hourly-weather-open-meteo-ecmwf-ifs): hourly weather and segment_to_weather_cell
   - 4.14 [external/pm25_zones/segment_to_sensor.parquet](#414-externalpm25_zonessegment_to_sensorparquet-which-roads-are-near-which-sensor): roads near each PM2.5 sensor
   - 4.15 [external/pm25_zones/zone_hourly.parquet](#415-externalpm25_zoneszone_hourlyparquet-pollution-and-nearby-traffic-per-sensor-and-hour): pollution and nearby traffic per sensor and hour
   - 4.16 [traffic_runs/runs_&lt;day&gt;.parquet](#416-traffic_runsruns_dayparquet-where-along-each-road-the-colours-were): where along each road the colours were
5. [How the tables connect, plus a tested loading script](#5-how-the-tables-connect-plus-a-tested-loading-script)
6. [Still planned](#6-still-planned)
7. [Building the dataset yourself (build_all.py)](#7-building-the-dataset-yourself-build_allpy)
8. [Known limits and caveats](#8-known-limits-and-caveats)
9. [Credits and licences](#9-credits-and-licences)

---

## 0. The dataset in one minute

- **Source.** Google Maps screenshots of Lahore with the traffic layer switched on, provided by our course TA, **Aleem Shakeel**. One screenshot about every 16 minutes, from 2025-06-11 to 2025-10-14: 113 days and 9,476 PNG images. Each image is 6800 × 7600 pixels, and together they take 262 GB. The images sit on an external drive at `D:\Lahore\Images\PNG\<day>\<YYYY-MM-DD_HH-MM-SS>.png`. One pixel is about 4 m on the ground, so each image covers roughly 28 km × 31 km of the city.
- **Roads.** We cut Lahore's main roads (from OpenStreetMap) into **4,577 road segments**, one for each direction of travel. They are linked by **8,031 connections**, one for each place where traffic can drive from one segment into the next. This is the **graph**.
- **Traffic.** For every screenshot and every segment we measure what share of the segment's length Google draws in each colour: green, orange, red or dark red. We also record how much of the segment we could see at all.
- **Result.** A table with one row per (screenshot, segment): **43,371,652 rows**, which turns into a model-ready array of shape **time × segments × features**.
- **Runs.** For every screenshot and segment, the stretches of one colour, with their position in metres from the segment's start: **117,500,358 rows** (section 4.16).
- **Clean index.** Flags for the 47 blank screenshots and the 17 segments that are never or almost never seen (section 4.12).
- **Extra.** Hourly PM2.5 air pollution from 22 low-cost sensors in Lahore (OpenAQ), of which 7 are good enough to use. Hourly weather for 32 model grid cells (Open-Meteo, ECMWF IFS). A sensor-zone table that puts each sensor's PM2.5 next to the traffic on the roads within 1.5 km, hour by hour (sections 4.13–4.15).
- **Built and checked.** `phase1/build_all.py` built everything on 2026-12-09 (section 7). Status FINISHED_OK, 0 errors. The self-check passed (section 4.11).

All times are **Lahore local time** (Asia/Karachi, UTC+5, no daylight saving).

---

## 1. Glossary in plain words

**In short:** a *segment* is one direction of a piece of road and is a node of the graph. An *edge* means "you can drive from this segment into that one". *Observed* means we really saw a Google traffic line; everything else is *unknown*, never "free".

### Segment (= a graph node)

A **segment** is a piece of a main road, usually about 270–540 m long (the median is 446 m), **in one direction of travel**. A two-way road gives two segments, one for each direction. A one-way road, or one side of a divided road, gives one segment.

```
  A two-way road between two junctions becomes TWO segments:

      junction P                         junction Q
          •────────── seg 0 ──────────────▶•      (traffic going east)
          •◀───────── seg 1130 ────────────•      (traffic going west)

  Real example: seg 0 and seg 1130 are the two directions of
  Wellington Mall (535.6 m and 560.0 m long).
```

The two directions are not always cut at exactly the same points, so their lengths can differ a little, as in the example above.

Every segment has a whole-number id, `seg_id`, from 0 to 4576. **In this dataset the nodes of the graph are segments, not intersections.**

### Edge / connection

An **edge** from segment A to segment B means: "a car can drive from A straight into B at a junction." Edges have a direction. A → B does not mean B → A.

Here is a real piece of the graph around seg 0 (Wellington Mall) and seg 1 (Wellington Mall → Tufail Road):

```
   Abid Majeed Road            junction 5286676780
   (Featherston Road)                  │
        •──── seg 2211 ────▶•──── seg 0 ────▶•──── seg 1 ────▶•──┬──▶ seg 2512 (Tufail Road)
                         Wellington Mall     │  Wellington Mall / │
                                             │  Tufail Road       ├──▶ seg 2825 (Munir Road)
                                             │                    └──▶ seg 4452 (Munir Road)
                                             ▼
                                        seg 2922 (unnamed one-way side road, 158 m)

  edges:  seg 2211 → seg 0     (Featherston Road into Wellington Mall)
          seg 0    → seg 1     (carry on along Wellington Mall)
          seg 0    → seg 2922  (turn off into the side road)
          seg 1    → seg 2512, seg 1 → seg 2825, seg 1 → seg 4452
```

These are the real rows of `adjacency.parquet` for seg 0: `0 → 1` and `0 → 2922`, both at junction `5286676780`. The only edge *into* seg 0 is from seg 2211.

**U-turns are never edges.** Seg 0 → seg 1130 (back along Wellington Mall the other way) is not in the graph.

### Node vs intersection: why intersections are not the nodes

In many road graphs (including raw OpenStreetMap) the **nodes are intersections** and the **roads are the edges**. We flip that around: **roads are the nodes** and **"can drive from this road into that road" is the edge**. This is called a *line graph*. Three reasons:

1. **The traffic colour belongs to a road, not to a junction.** Google colours a stretch of road. Graph neural networks (GNNs: neural networks that work on graphs) put the features on nodes, so the roads must be the nodes.
2. **Direction matters.** One side of a road can be jammed while the other side is free. Having one node per direction keeps those apart.
3. **Turns are captured.** An edge exists only where a driver can really make that move. No U-turns, and no driving the wrong way up a one-way street.

```
  Usual road graph                       Our graph (line graph)
  (junctions = nodes, roads = edges)     (roads = nodes, "drive into" = edges)

     P ───road a───▶ Q ───road b───▶ R          [a] ──────▶ [b]
```

### Adjacency matrix A[i][j] and edge_index

From the lectures: the **adjacency matrix** `A` is an N × N table (here N = 4,577), with `A[i][j] = 1` if there is an edge from node i to node j, and `0` otherwise.

```
            to →   seg 0   seg 1   seg 2922  ...
  from ↓
  seg 0             0       1        1
  seg 1             0       0        0
  seg 2211          1       0        0
```

Our `A` is **directed**, so it is not symmetric: `A[0][1] = 1` but `A[1][0] = 0`. It is also very **sparse** (almost all zeros). Only 8,031 of the 20.9 million cells are 1, and most segments have 1 to 3 outgoing edges.

Storing 20.9 million mostly-zero numbers wastes memory, so we store only the 1s, in two equivalent ways:

- **`adjacency.parquet`**: a table with one row per edge (`src`, `dst`, plus extra info).
- **`edge_index.npy`**: the PyTorch Geometric format. It is an array of shape `(2, 8031)`: row 0 holds the `src` ids and row 1 the `dst` ids. Column k is edge k.

```
  edge_index = [[   0,    0, 1130, 1129, ...],     ← from (src)
                [   1, 2922, 2922,    1, ...]]     ← to   (dst)
```

### Directed vs two-way

- A **one-way** road (in OSM terms) allows traffic in one direction only. It gives one segment.
- A **two-way** road allows both directions. It gives two segments, one per direction.
- The **graph** is always **directed**, even for two-way roads, because each direction is its own segment.

1,192 of the 8,031 edges come in both directions (A → B and B → A both exist). This happens, for example, where a side road and a main road meet and you can turn either way.

### Observed vs unknown

For each segment in each screenshot, **observed** means we could actually see a Google traffic line on that part of the road. Anything not observed is **unknown**. It is *not* "free", because we simply don't know. A part of a road can be unknown because:

- Google draws no traffic line there (some quieter roads, or short gaps);
- a map tile failed to load (see the next entry);
- the road runs outside the edge of the screenshot.

```
  one segment, 500 m long, in one screenshot:

  |=====green=====|==orange==|..........unknown..........|
  0 m           150 m      250 m                        500 m

  frac_observed = 250/500 = 0.50     frac_moderate = 100/500 = 0.20
  (green is not stored: free = 0.50 - 0.20 - 0 - 0 = 0.30)
```

### Failed tiles

Google Maps draws the map as square **tiles** of 256 × 256 pixels. Sometimes some tiles fail to load and show up as a flat light-grey block with no roads and no traffic. We detect these blocks (`pixels.failed_tile_mask`). **Roads under a failed tile count as unknown, never as free.** The share of each screenshot covered by failed tiles is stored in `timestamps.parquet` as `failed_tile_frac`.

```
  a screenshot cut into tiles:   ┌────┬────┬────┐
                                 │ ok │ ok │░░░░│   ░░ = failed tile (flat grey):
                                 ├────┼────┼────┤        roads under it are UNKNOWN
                                 │ ok │░░░░│ ok │
                                 └────┴────┴────┘
```

1,066 of the 9,476 screenshots have some failed tiles. 902 of them lose more than 20% of the image, usually about 27%. 16 screenshots are 99.9–100% failed (for example 2025-06-12 16:02:15), so nothing on them can be read. They are flagged as blank in the clean index (section 4.12).

### Colour levels

Google's traffic layer colours each road by how traffic is moving compared with normal.

| Level (our name) | Google colour | Plain meaning | Stored as (traffic table) | Stored as (runs table, `level`) |
|---|---|---|---|---|
| free | green | moving normally | not stored. Compute it as `frac_observed − frac_moderate − frac_heavy − frac_severe` | 1 |
| moderate | yellow / orange | somewhat slow | `frac_moderate` | 2 |
| heavy | red | slow | `frac_heavy` | 3 |
| severe | dark red | very slow, nearly stopped | `frac_severe` | 4 |
| (unknown) | no line, failed tile, or off-image | we can't tell | `1 − frac_observed` | 0 |

**These are Google's map states, not measured speeds.** We don't know the exact speed behind each colour, and Google doesn't publish it.

### Coverage

**Coverage** (`google_coverage` in `segments.parquet`) is how much of a segment's length had a Google traffic line on it. We measured it on 6 good reference screenshots from 2025-06-11 and took the median. Google doesn't draw traffic on every road, so we **kept only road pieces with at least 50% coverage**. Across the 4,577 segments the coverage ranges from 0.50 to 1.00, with a median of 1.00. 2,336 segments are fully covered (1.0) and 230 are below 0.75.

### OSM / OpenStreetMap

**OpenStreetMap (OSM)** is a free, volunteer-made map of the world, a bit like Wikipedia for maps. We took Lahore's road network from OSM (downloaded in our first prototype, `prototype/`, with the `osmnx` Python package). OSM gives each road a type, a name, a number of lanes, a speed limit and so on, and these become our road attributes.

### OSM node id

In OSM, a **node** is a point on the map, such as a junction or a bend. Each node has a large id number, for example `5286676780`. In our files:

- `start_node`, `end_node` (in `segments.parquet`) and `via_node` (in `adjacency.parquet`) are OSM node ids. They are stored as **text**, not numbers.
- Some look like `8014167305-10977583776-0@0.500`. This is **not a real OSM node**. It is a point we made ourselves by cutting a long OSM road piece. It reads as "50.0% of the way along the OSM piece from node 8014167305 to node 10977583776 (key 0)". There are 830 such cut points.
- `u`, `v` (in `segment_parts.parquet` and `edges_static.parquet`) are OSM node ids stored as integers.
- `osmid` (in `segments.parquet`) is the id of the OSM *way*, meaning the road object, not the point.

You normally don't need these ids. They exist so that everything can be traced back to OSM.

### Other words used in this file

| word | meaning |
|---|---|
| parquet | a compressed table file. Read it with `pandas.read_parquet(path)`. Unlike CSV, it keeps column types and time zones. |
| `.npy` | a saved NumPy array. Read it with `numpy.load(path)`. |
| metadata | extra information stored inside a file next to the table (here: file name, failed-tile share, …). |
| tz-aware timestamp | a date-time that carries its time zone (here `+05:00`). |
| int32, int64, float32, double … | number types: whole numbers (int) or decimals (float/double); the digits say how much memory each value takes. |
| mask | a True/False array that says which values to use. "Masked" = left out. |
| loss mask | a mask used while training, so the model is only scored on values we really saw. |
| one-hot | turning a category (e.g. road type) into several 0/1 columns, one per value. |
| strongly connected | a set of roads where you can drive from any of them to any other. |
| WKT | "well-known text": a way to write a shape as text, e.g. `LINESTRING (74.37 31.52, 74.38 31.51)`. |
| EPSG:4326 | the ordinary longitude/latitude coordinate system (WGS84). |
| zstd | a compression method. pandas handles it automatically. |

---

## 2. The big picture: from screenshot to model input

**In short:** each screenshot is read pixel by pixel along every road line. The colours are added up per segment. The result is one table row per segment per screenshot, which you reshape into a time × segments × features array.

```
 ┌──────────────────────────────┐
 │ 1. SCREENSHOT (PNG)          │  D:\Lahore\Images\PNG\2025-06-11\2025-06-11_14-11-15.png
 │    Google Maps traffic layer │  6800 × 7600 px, one every ~16 min
 └──────────────┬───────────────┘
                │  pixels.py / fast_read.py
                │  • find failed (grey) tiles     → "unknown"
                │  • classify each coloured pixel → green / orange / red / dark red
                ▼
 ┌──────────────────────────────┐
 │ 2. COLOUR ALONG EACH ROAD    │  The OSM roads are laid on the image (alignment.json).
 │    LINE                      │  Every ~1 px along every drawn road line gets a level:
 │                              │  0 unknown, 1 free, 2 moderate, 3 heavy, 4 severe
 └──────────────┬───────────────┘
                │  extract_runs.py (called by run_full.py / build_all.py):
                │  join the pieces of each segment in driving order (segment_parts.parquet)
                ▼
 ┌──────────────────────────────┐
 │ 3a. PER-SEGMENT SHARES       │  seg 1 @ 14:11 → observed 1.00, moderate 0.10,
 │                              │                 heavy 0.15, severe 0.20
 │ 3b. PER-SEGMENT RUNS         │  seg 2 @ 14:11 → green 0–61.35 m, dark red 61.35–89.98 m,
 │                              │                 green 89.98–216.76 m
 └──────────────┬───────────────┘
                │  one parquet per image, then combined per day
                ▼
 ┌──────────────────────────────┐
 │ 4. TABLES                    │  traffic/traffic_<day>.parquet     (shares, long format)
 │                              │  traffic_runs/runs_<day>.parquet   (runs)
 │                              │  traffic/timestamps.parquet        (one row per image)
 │                              │  graph/segments.parquet, adjacency.parquet (fixed)
 └──────────────┬───────────────┘
                │  your code (section 5)
                ▼
 ┌──────────────────────────────┐
 │ 5. MODEL-READY ARRAYS        │  X[t, n, c]   T × 4577 × C   (time × segments × features)
 │                              │  edge_index   2 × 8031
 │                              │  static road features  4577 × k
 └──────────────────────────────┘
```

The **graph is frozen** (built once, never changed). It was built from OSM as downloaded for 2025-06-11, and the same 4,577 segments and the same pixel positions are used for every one of the 9,476 images. So `seg_id` 17 means the same piece of road in June and in October.

---

## 3. Folder layout

**In short:** the code is in `phase1/`, the dataset is in `phase1/output2/`. The screenshots themselves are on the external drive, not in the project.

Paths are relative to the project root `G:\My Drive\MS AI\Semester_3\DLforTimeSpaceGraph\project\project\`.

```
project/
├── DATASET_GUIDE.md            the short guide (start here)
├── DATASET_REFERENCE.md        ← this file (full reference)
├── DATASET_GUIDE_before_output2.md   the previous single-file guide (kept for reference)
├── README.md                   (title only)
├── requirements.txt            osmnx, opencv-python, scikit-image, numpy (also needs pandas, pyarrow, geopandas, scipy, psutil, requests)
├── sample_dataset/2025-06-11/  the 42 screenshots of the first day (a local copy). REQUIRED: the extractor
│                               reads 6 reference screenshots from here. Don't delete it.
├── prototype/                    our first prototype (written by our team). Kept as-is, read-only.
│   ├── osm_vs_image.py         aligns OSM roads to the screenshot; finds one or two drawn lines per road
│   ├── graph_traffic.py        colour rules, matching colour to roads, cleaning short runs
│   ├── main.ipynb, viewer_*.html
│   └── osm_check/              raw OSM download (graph_all_2025-06-11_a4d967.graphml), main-road graphs,
│                               scores.json (image alignment), map viewers (*.js)
└── phase1/                     OUR PIPELINE
    ├── build_all.py            ONE command: builds all of output2/ (extract, then clean/weather/PM2.5, then checks)
    ├── run_full.py             runs the extraction over the whole archive for many hours, resumable, with a log
    ├── extract_runs.py         reads each screenshot once and writes both the shares and the runs
    ├── extract_traffic.py      the shared reading code (colours per segment); also builds the *_static tables
    ├── roadgraph.py            helpers: rebuild the "main roads" graph from raw OSM (road classes, merging)
    ├── build_graph.py          builds the frozen segment graph (run once; normally never again)
    ├── pixels.py               helpers: image ↔ map coordinates, colour masks, failed-tile detection
    ├── fast_read.py            faster, lower-memory versions of the prototype's colour/matching functions (same rules)
    ├── qa_extract.py           quality checks (writes PNGs, changes nothing)
    ├── build_clean_index.py    writes output2/clean/ (screenshot and segment flags)
    ├── build_weather.py        Open-Meteo weather → output2/external/weather/
    ├── build_pm25_zones.py     writes output2/external/pm25_zones/ (needs clean/ and weather/ first)
    ├── external/openaq/        scripts that download and clean the PM2.5 data (README.md, dl.py, build_dataset.py, ...)
    └── output2/                THE DATASET
        ├── graph/              the frozen road graph (fixed: same for every image)
        │   ├── segments.parquet           the road list: 4,577 segments (graph nodes)
        │   ├── segments.gpkg              the same, with road shapes, for QGIS
        │   ├── adjacency.parquet          8,031 connections (graph edges)
        │   ├── edge_index.npy             the same edges as a 2 × 8031 array
        │   ├── segment_parts.parquet      which OSM road pieces make up each segment
        │   ├── segments_static.parquet    per segment: direction seen? share inside the image?
        │   ├── edges_static.parquet       internal: OSM piece → drawn line
        │   ├── lines_static.parquet       internal: pixel positions of every drawn line
        │   ├── osm_main_roads.graphml     main-road OSM graph (all 12,426 directed pieces)
        │   ├── osm_main_roads_covered.graphml   only the pieces Google draws (8,048)
        │   ├── alignment.json             map → pixel transform (frozen)
        │   └── build_summary.json         counts and settings of the graph build
        ├── traffic/            the traffic shares (complete: 113 days, 9,476 screenshots)
        │   ├── 2025-06-11/ … 2025-10-14/  113 day folders, one small parquet per screenshot
        │   ├── traffic_2025-06-11.parquet … 113 combined files, one per day  ← USE THESE
        │   ├── timestamps.parquet         one row per screenshot processed
        │   ├── run_log.txt                progress log of the extraction
        │   └── run_STATUS.txt             one-word status: FINISHED_OK (see section 7)
        ├── traffic_runs/       where along each road the colours were (113 days, 9,476 screenshots)
        │   ├── 2025-06-11/ … 2025-10-14/  113 day folders, one parquet per screenshot
        │   ├── runs_2025-06-11.parquet …  113 combined files, one per day  ← USE THESE
        │   └── README.md
        ├── clean/              the clean index (flags only, nothing deleted)
        │   ├── screenshot_flags.parquet   9,476 rows: is_blank, usable, ...
        │   ├── segment_flags.parquet      4,577 rows: observed_rate, always_mask, ...
        │   └── README.md
        ├── external/weather/   hourly weather, Open-Meteo ECMWF IFS
        │   ├── weather_cells.csv          32 grid cells
        │   ├── weather_hourly.parquet     32 cells × 3,024 hours
        │   ├── weather_units.csv          variable → unit
        │   ├── segment_to_weather_cell.parquet   seg_id → nearest cell
        │   ├── _discovery_cells.csv       working file from finding the grid cells (not needed for use)
        │   ├── raw/                       untouched API answers (JSON)
        │   └── README.md
        ├── external/pm25_zones/   PM2.5 ↔ traffic link
        │   ├── segment_to_sensor.parquet  roads within 1.5 / 2.5 km of each usable sensor
        │   ├── zone_hourly.parquet        7 sensors × 3,024 hours: PM2.5 + zone traffic + weather
        │   └── README.md
        ├── external/openaq/    PM2.5 air pollution
        │   ├── pm25_hourly.parquet        22 sensors × 3,024 hours
        │   ├── locations.csv              one row per sensor
        │   ├── locations_meta.json        raw metadata scraped from OpenAQ Explorer pages
        │   ├── health_report.md           quality report + verdict per sensor
        │   └── raw/<location_id>/         original downloaded files (2,078 .csv.gz)
        ├── _reference/traffic/  5 days of per-image share files from an earlier run, for the self-check (section 4.11)
        ├── post_logs/           output of the 3 post scripts (build_clean_index.txt, build_weather.txt, build_pm25_zones.txt)
        ├── build_STATUS.txt     FINISHED_OK
        ├── build_log.txt        one line per build step
        ├── check_report.txt     result of the self-check
        └── check_per_image.csv  self-check result per screenshot
```

**State of `output2/`:** complete. 113 day folders and 113 combined files in both `traffic/` and `traffic_runs/` (`2025-06-11` to `2025-10-14`), 9,476 screenshots, 43,371,652 share rows and 117,500,358 run rows. On disk the combined day files take about 0.16 GB (shares) and 0.97 GB (runs). The build finished with status FINISHED_OK and 0 errors (section 7).

An earlier copy of the dataset (the folder `phase1/output/`, built on 2026-12-05 with the same code and settings) has been archived offline. It is not needed: `output2` has everything it had, plus the runs.

---

## 4. Every table and file, one by one

Each subsection says what one row is, shows real rows, and explains every column (with units) and every value of every category column.

### 4.1 graph/segments.parquet (and segments.gpkg)

**In short:** the list of roads. One row per segment (one direction of one piece of road). It gives each `seg_id` its length, type, name and location.

**One row = one road segment in one direction = one graph node.** 4,577 rows, `seg_id` 0 to 4576, with no gaps.

**Real example rows** (the geometry column is left out):

| seg_id | start_node | end_node | name | road_type | highway | oneway | lanes | length_m | n_parts | google_coverage | osmid | mid_lon | mid_lat |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 12125077608 | 5286676780 | Wellington Mall | secondary | secondary | False | 2 | 535.6 | 1 | 0.697 | 618193599 | 74.377077 | 31.520213 |
| 1 | 5286676780 | 9280852105 | Wellington Mall;Tufail Road (Wellington Road) | secondary | secondary | False | 2 | 208.7 | 4 | 1.000 | 618193599;901311365;859808535 | 74.378547 | 31.517334 |
| 2 | 12352290925 | 12352290952 | Katchery Road | secondary | secondary | True | None | 216.8 | 1 | 1.000 | 545757116 | 74.306691 | 31.572326 |
| 3 | 2944029726 | 9186328764 | None | secondary | secondary | True | None | 234.1 | 4 | 1.000 | 290912175;290912176 | 74.308487 | 31.571155 |
| 13 | … | … | MM Alam Road | tertiary | tertiary | True | … | 236.5 | … | … | … | … | … |

For all of these, `maxspeed`, `ref` = None and `bridge`, `tunnel` = False.

**Columns**

| name | type | unit | plain meaning |
|---|---|---|---|
| seg_id | int64 | – | segment id, 0–4576. The key used in every other table. |
| start_node | text | – | OSM node id where the segment starts (or a cut point `u-v-key@fraction`, see the glossary) |
| end_node | text | – | OSM node id where it ends |
| name | text or None | – | road name(s) from OSM. Several names are joined with `;`. 1,352 segments have no name. 1,240 names contain Urdu script (e.g. لاہور رنگ روڈ = Lahore Ring Road). |
| road_type | text | – | simplified road class (5 values, see below) |
| highway | text | – | raw OSM road tag(s), several joined with `;` (65 different combinations, see below) |
| oneway | bool | – | True = this road allows traffic in one direction only (OSM) |
| lanes | text or None | lanes | number of lanes from OSM, often missing; may be a list like `4;3` |
| maxspeed | text or None | km/h | speed limit from OSM, often missing; may be a list like `120;50` |
| ref | text or None | – | official road number, e.g. `M-2`, `N-5`, `L-20` |
| bridge | bool | – | True = at least one part of the segment is on a bridge or flyover |
| tunnel | bool | – | True = at least one part is in a tunnel or underpass |
| length_m | double | metres | length of the segment along the road |
| n_parts | int64 | count | how many OSM road pieces make up this segment (1–10) |
| google_coverage | double | 0–1 | share of the length on which Google draws a traffic line (median over 6 reference images). Always ≥ 0.5 by design. |
| osmid | text | – | OSM way id(s), joined with `;` |
| mid_lon, mid_lat | double | degrees | longitude and latitude of the segment's midpoint (WGS84). Useful for maps and for matching to weather or pollution. |
| geometry_wkt | text | – | the road's shape as a WKT line `LINESTRING (lon lat, lon lat, …)`, from start to end. Read it with `shapely.wkt.loads`. |

`length_m` statistics: mean 423.5 m, median 446.4 m, quartiles 268.5–541.2 m, min 5.2 m, max 1,135.8 m. 462 segments are shorter than 100 m. These are mostly tiny slip-road or junction stubs that couldn't be merged into a neighbour (see section 8).

**Why are some values lists joined by `;`?** A segment is built from several OSM road pieces (`n_parts`). When those pieces carry different tags, all the distinct values are kept, in order of appearance, joined by `;`. For example, seg 1 runs over three OSM ways, so its `osmid` is `618193599;901311365;859808535` and its name is `Wellington Mall;Tufail Road (Wellington Road)`. These are **plain text strings**, not Python lists. Split them with `.str.split(";")` if you need to.

#### road_type: every value

The best (highest) main class among the segment's OSM tags, taken from its first part. A `_link` (slip road) counts as its parent class.

| value | count | real-life meaning | Lahore examples from the data |
|---|---|---|---|
| motorway | 465 | high-speed, access-controlled roads | Lahore Ring Road (L-20, لاہور رنگ روڈ, 249 segments), M-2 Motorway (ایم 2 موٹروے, 67) |
| trunk | 256 | major national highways / arterials | Canal Road (نہر سڑک), Ferozepur Road (فیروزپور روڈ), Grand Trunk Road (گرینڈ ٹرنک روڈ), Sheikhupura Road (N-60), Lahore Okara Road |
| primary | 819 | main city arteries | Raiwind Road, Multan Road (N-5), Wahdat Road, Circular Road (سرکلر روڈ), Allama Iqbal Road |
| secondary | 1,726 | important connecting roads | Wellington Mall, Katchery Road, Sher Shah Road, Ghazi Road |
| tertiary | 1,311 | smaller through roads between neighbourhoods | MM Alam Road, 2nd Avenue, Jan Muhammad Road, Gaddafi Stadium Roundabout |

Odd but real: 2 segments have `road_type = motorway` although they are mostly ordinary roads (seg 657 "Jaranwala Road" and seg 2921 "Wapda Town Shahpur Flyover"). Their `highway` is `motorway_link;primary`, meaning their first part is a motorway slip road. If road class matters to your analysis, look at `highway` as well.

#### highway: the raw OSM tag

There are 65 different values in the data. The building blocks are:

| block | meaning |
|---|---|
| `motorway`, `trunk`, `primary`, `secondary`, `tertiary` | the road class, as above |
| `..._link` (e.g. `primary_link`) | a **slip road**: a ramp or connector between two roads, for example the curve from a flyover down to the road below. 1,329 segments include at least one `_link` part. |
| `residential` | a neighbourhood street. It appears only in `tertiary;residential` (2 segments, both West Canal Bank Road), where one small part is tagged residential. |
| `a;b;c` | the segment is made of OSM pieces with different tags (866 segments) |

The most common values: `secondary` 1,235, `tertiary` 1,044, `primary` 418, `motorway` 268, `secondary_link` 179, `secondary;secondary_link` 178, `primary;primary_link` 168, `motorway_link` 140, `primary_link` 139, `trunk` 127, `tertiary_link` 86, `tertiary;tertiary_link` 84, `trunk_link` 75, `secondary;tertiary` 62. Each of the remaining 51 combinations covers 49 segments or fewer (many only 1–5), e.g. `primary_link;primary` 49, `tertiary;primary` 11, `motorway_link;trunk_link` 1.

Slip roads are usually short and unnamed. Examples: seg 46 (`motorway_link`, 407 m), seg 195 (`trunk_link`, 10 m), seg 19 (`primary_link`, 16.5 m).

#### oneway: every value

| value | count | meaning |
|---|---|---|
| True | 2,940 | OSM says traffic may only go one way on this road. This includes each side of a divided road (a road with a median), which OSM maps as two separate one-way roads. Examples: Katchery Road (seg 2), MM Alam Road (seg 13), Raiwind Road (seg 24). |
| False | 1,637 | a two-way road. It has a twin segment for the other direction. Example: Wellington Mall (seg 0 and seg 1130). |

**Careful:** `oneway` describes the *road*. It doesn't tell you whether Google draws one line or two. That is `direction_observed` (section 4.5).

#### bridge, tunnel: every value

| column | True | False | meaning of True | examples |
|---|---|---|---|---|
| bridge | 579 | 3,998 | some part is on a bridge or flyover | Raiwind Road (seg 37), Pine Avenue (229), Gulshan-e-Ravi Road (368) |
| tunnel | 113 | 4,464 | some part is in a tunnel or underpass | Kalma Chowk Underpass (550, 551), Canal Road underpasses (385, 390, 394) |

Both are True if **any** part of the segment is a bridge or tunnel, not necessarily all of it.

#### lanes (number of lanes, from OSM): every value

3,864 of 4,577 (84%) are **missing** (None). The values present:

| value | count | | value | count |
|---|---|---|---|---|
| 2 | 326 | | 2;3 | 8 |
| 3 | 251 | | 3;2 | 7 |
| 4;3 | 37 | | 3;1 | 5 |
| 1 | 36 | | 6 | 4 (all Ghazi Road) |
| 4 | 30 | | 3;6, 1;3 | 2 each |
| | | | 3;5, 3;4;2, 4;2;3, 4;2, 5;3 | 1 each |

A value like `4;3` means the segment's parts have 4 lanes and 3 lanes (e.g. M-2 Motorway, seg 330). The text is stored as written in OSM. If you need a number, take the first value, the minimum or the mean, and say which one you used.

#### maxspeed (speed limit in km/h, from OSM): every value

3,924 (86%) are **missing**. Values present: `100` 148 (mostly the Ring Road), `60` 137, `80` 121, `70` 51, `80;100` 34, `100;120` 34, `40` 30, `120;50` 30 (M-2 Motorway, where the main road and slip road have different limits), `20` 17, `30` 16, `50` 9, `100;60` 6, then 14 more combinations with 1–2 segments each (`60;30`, `120;100`, `120`, `120;60`, `60;40`, `60;100`, `80;30`, `60;120`, `70;100`, `100;40`, `100;70`, `110`, `100;80`, `40;60`). A list again means the parts have different limits.

#### ref (official road number): every value

4,131 missing. Values present: `L-20` 250 (Lahore Ring Road), `N-5` 108 (National Highway 5: Multan Road, GT Road), `M-2` 67 (M-2 Motorway), `N-60` 11 (Sheikhupura Road), and a few local DHA labels: `Sec DD EE Rd Ph 4` 5, `Phase 4 DHA` 3, `Sec DD EE Rd Ph 4;Phase 4 DHA` 1, `Sec DD EE RD Ph 4` 1.

#### n_parts: every value

1: 2,330, 2: 1,118, 3: 580, 4: 323, 5: 144, 6: 45, 7: 17, 8: 14, 9: 1, 10: 5.

#### segments.gpkg (for QGIS)

The same table with real line shapes, in **GeoPackage** format (a map file; one layer called `segments`, lines, coordinate system EPSG:4326 = ordinary longitude/latitude). Open it in QGIS by dragging it in, or in Python with `geopandas.read_file(...)`. Use it to look at the roads on a map. Code that doesn't need shapes should read the parquet.

---

### 4.2 graph/adjacency.parquet

**In short:** the connections between roads. One row per "you can drive from this segment into that one". This is the graph's edge list.

**One row = one graph edge = "traffic can drive from segment `src` into segment `dst`".** 8,031 rows. No duplicates, no self-loops (A → A), no U-turns.

**Real example rows**

| src | dst | via_node | dist_m |
|---|---|---|---|
| 0 | 1 | 5286676780 | 372.2 |
| 0 | 2922 | 5286676780 | 346.9 |
| 1130 | 2922 | 5286676780 | 359.1 |
| 1129 | 1 | 8372683392 | 209.0 |
| 1 | 2825 | 626369679 | 272.4 |
| 2825 | 1 | 626369679 | 272.4 |

| name | type | unit | plain meaning |
|---|---|---|---|
| src | int64 | – | `seg_id` of the segment you come from |
| dst | int64 | – | `seg_id` of the segment you drive into |
| via_node | text | – | OSM node id of the junction where you pass from `src` to `dst` (830 rows use a cut point `u-v-key@f`) |
| dist_m | double | metres | (length of src + length of dst) / 2, a rough midpoint-to-midpoint driving distance. Range 32.6–1,074.6 m, median 441.6 m. Can be used as an edge weight. |

Notes:

- A segment can be **entered or left in its middle** if a junction lies along it. That is why seg 1130 (Wellington Mall going the other way) can turn into seg 2922 at the same junction as seg 0: seg 1130 passes junction 5286676780 partway along.
- **Out-degree** (edges leaving a segment): 0 for 144 segments, 1 for 2,175, 2 for 1,345, 3 for 602, 4 for 224, then 5–8 for the rest. **In-degree** (edges coming in) is 0 for 154 segments. A segment with no way out usually ends where the next piece of road was dropped because Google draws no traffic line on it. 40% of these dead ends are slip roads, and only about 1 in 5 lies near the edge of the map. In the real city the road continues, but our graph stops there.
- The graph has one big "strongly connected" part of 4,082 segments, meaning you can drive from any of them to any other. The other 495 hang off it: you can drive into them but not back out, or the other way round, for the reason above.

---

### 4.3 graph/edge_index.npy

A NumPy array of shape **(2, 8031)**, type int64. `edge_index[0]` is `adjacency.src` and `edge_index[1]` is `adjacency.dst`, **in the same row order** (we checked this). It is ready for PyTorch Geometric: `torch.from_numpy(np.load(...))`.

```
[[   0    0 1130 1129 1129 ...]
 [   1 2922 2922    1 1130 ...]]
```

---

### 4.4 graph/segment_parts.parquet

**In short:** fixed map plumbing. It lists which OSM road pieces make up each segment, in driving order. It holds **no traffic**. Only the extraction uses it (see the FAQ in [DATASET_GUIDE.md](DATASET_GUIDE.md#7-common-questions-faq)).

**One row = one piece of OSM road used by a segment.** 8,878 rows. This table links our segments back to OSM. The extraction uses it to join the colours of the pieces into one segment.

```
  seg 1 (208.7 m) is made of 4 OSM pieces, joined in driving order:

  5286676780 ─part 0─▶ 8372683392 ─part 1─▶ 626369679 ─part 2─▶ 8372683386 ─part 3─▶ 9280852105
              24.34 m              76.41 m             10.95 m               97.00 m
```

**Real example rows**

| seg_id | part | u | v | key | frac_from | frac_to | length_m |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 12125077608 | 5286676780 | 0 | 0.0 | 1.0 | 535.62 |
| 1 | 0 | 5286676780 | 8372683392 | 0 | 0.0 | 1.0 | 24.34 |
| 1 | 1 | 8372683392 | 626369679 | 0 | 0.0 | 1.0 | 76.41 |
| 1 | 2 | 626369679 | 8372683386 | 0 | 0.0 | 1.0 | 10.95 |
| 1 | 3 | 8372683386 | 9280852105 | 0 | 0.0 | 1.0 | 97.00 |

| name | type | unit | plain meaning |
|---|---|---|---|
| seg_id | int64 | – | which segment |
| part | int64 | – | order of this piece within the segment (0 = first, in driving direction) |
| u, v, key | int64 | – | the OSM piece: from node u to node v (key separates parallel pieces between the same two nodes) |
| frac_from, frac_to | double | 0–1 | which stretch of that OSM piece is used. (0, 1) = all of it. A long piece cut in two gives (0, 0.5) and (0.5, 1). |
| length_m | double | metres | length of this stretch |

---

### 4.5 graph/segments_static.parquet

**In short:** two fixed facts per segment: does Google draw a separate line for this direction, and how much of the segment lies inside the screenshot.

**One row per segment** (4,577 rows). These facts don't change over time and come from how Google draws the road.

**Real example rows**

| seg_id | direction_share | direction_observed | frac_in_image |
|---|---|---|---|
| 0 | 0.000 | False | 1.0 |
| 1 | 0.883 | True | 1.0 |
| 2 | 1.000 | True | 1.0 |
| 348 | 1.000 | True | 0.000 |
| 607 | 1.000 | True | 0.516 |

| name | type | unit | plain meaning |
|---|---|---|---|
| seg_id | int64 | – | segment id |
| direction_share | double | 0–1 | share of the segment's length where Google draws a **separate line for this direction** |
| direction_observed | bool | – | `direction_share ≥ 0.5`: is the reading really for *this* direction? |
| frac_in_image | double | 0–1 | share of the segment's length that lies **inside the screenshot**. 0 = completely off the picture. |

**Why direction matters.** On a two-way road, Google sometimes draws **two lines side by side**, one per direction, each with its own colour. Sometimes, usually on narrower roads, it draws **one line** for both directions together.

```
  Google draws TWO lines            Google draws ONE line
  (direction_observed = True)       (direction_observed = False)

  ════ red ════▶  seg A             ════ orange ════  seg A  and  seg B
  ◀═══ green ═══  seg B                               get the SAME reading
```

Pakistan drives on the **left**, so for each direction we read the line on the left-hand side.

**direction_observed: every value**

| value | count | meaning |
|---|---|---|
| True | 3,661 | the reading belongs to this direction alone. This is 2,913 one-way segments plus 748 two-way segments where Google draws two lines (e.g. Sher Shah Road segs 5 and 6, Katchery Road seg 4). |
| False | 916 | Google draws one line for both directions, so this segment and its twin get **the same reading**. This is 889 two-way segments (e.g. Wellington Mall segs 0 and 1130, Durand Road / ڈیورنڈ روڈ seg 45) plus 27 one-way segments where the one-way piece is short and the rest of the segment runs on a shared line (e.g. seg 61 حفیظ کاردار روڈ, direction_share 0.072). |

`direction_share` is mostly 0 (862 segments) or 1 (3,443), with a few in between, where only part of the segment has a separate line.

**frac_in_image: every value that is not 1**

All but 16 segments are fully inside the screenshot (`frac_in_image = 1.0`). The 16 are:

| frac_in_image | segments | road |
|---|---|---|
| 0.000 (fully outside) | 348, 2563 | Mohlanwal Road |
| 0.000 (fully outside) | 3808, 3809, 3810, 3945, 3946, 3947 | unnamed tertiary road |
| 0.158, 0.460 | 349, 2562 | Mohlanwal Road |
| 0.516, 0.522 | 607, 974 | Grand Trunk Road (گرینڈ ٹرنک روڈ) |
| 0.597, 0.600 | 3944, 3811 | unnamed tertiary road |
| 0.887, 0.944 | 2355, 2585 | Lahore Sheikhupura Road |

**Mask or drop the 8 segments with 0**: they can never be observed. Also consider masking those below about 0.6.

---

### 4.6 graph/edges_static.parquet and lines_static.parquet (internal helpers)

You don't need these to use the dataset. `extract_traffic.py --static` builds them once, so that every image is read on exactly the same pixel lines.

- **lines_static.parquet**: 7,191 rows, one per **drawn Google line**. 6,263 single lines (`side = both`, `n_lines = 1`) and 464 two-way roads with two lines (`side = ab` and `ba`, `n_lines = 2`). Columns: `line_id` (int64), `group` (int64, the road piece), `side` (text: `both` = one shared line, `ab` = the line for the direction from the piece's first node to its second, `ba` = the other direction), `n_lines` (int64, 1 or 2), `half_gap_px` (half the distance between the two lines, in pixels), `shift_px` (sideways correction, in pixels), `x`, `y` (lists of pixel positions along the line).
- **edges_static.parquet**: 8,048 rows, one per directed OSM piece kept in the graph. Columns: `u`, `v`, `key` (OSM piece), `line_id` (the line it reads), `reverse` (True for 1,321 pieces that read their line backwards, i.e. the second direction of a two-way piece; False for the rest), `direction_observed` (True for 6,334, False for 1,714; same meaning as in 4.5).

---

### 4.7 graph/alignment.json, build_summary.json and the graphml files

- **alignment.json**: the fixed formula that turns a map position (longitude/latitude at Google zoom level 15) into a pixel position in the 6800 × 7600 screenshot. It is a frozen copy of `prototype/osm_check/scores.json` from our first prototype. The alignment was checked to be stable from June to October, so the same formula is used for every image.
- **build_summary.json**: the counts and settings of the graph build. Main-road OSM graph: 6,302 nodes and 12,426 directed pieces. Pieces Google draws: 8,048. Segments: 4,577. Connections: 8,031. Largest strongly connected part: 4,082. Settings: `MIN_COVERAGE` 0.5, `MIN_SEG_M` 200, `MAX_SEG_M` 1000, `ABSORB_M` 100, `SPLIT_PIECE_M` 500, `STRAIGHT_DEG` 35, plus the 6 reference image names.
- **osm_main_roads.graphml / osm_main_roads_covered.graphml**: the OSM road graphs before and after dropping roads Google doesn't draw. Open them with `osmnx.load_graphml`. Only needed for rebuilding.

---

### 4.8 traffic/traffic_&lt;day&gt;.parquet and the per-image files

**In short:** the main data. For each segment at each screenshot: what share of its length we saw, and what share was orange, red and dark red. Green is not stored; you compute it.

- **traffic/&lt;day&gt;/&lt;YYYY-MM-DD_HH-MM-SS&gt;.parquet**: one small file per screenshot, with **4,577 rows** (one per segment). The image-level info (file name, failed-tile share, …) is stored inside the file as metadata. These files make the run resumable.
- **traffic/traffic_&lt;day&gt;.parquet**: all screenshots of one day stacked together. **Use these.** **One row = one segment at one screenshot time.** Rows = 4,577 × the number of screenshots that day. For 2025-06-11 that is 4,577 × 42 = **192,234 rows**. A full day of 89 screenshots gives 407,353 rows.

In total: 113 days, 9,476 screenshots, 9,476 × 4,577 = **43,371,652 rows** (the 113 day files take about 0.16 GB). Days have 84 screenshots on average (median 89, at most 90; the short days are listed in section 8).

**Real example rows** (2025-06-11 14:11:15, the first screenshot):

| timestamp | seg_id | frac_observed | frac_moderate | frac_heavy | frac_severe |
|---|---|---|---|---|---|
| 2025-06-11 14:11:15+05:00 | 0 | 0.681818 | 0.000000 | 0.000000 | 0.000000 |
| 2025-06-11 14:11:15+05:00 | 1 | 1.000000 | 0.101041 | 0.146453 | 0.201373 |
| 2025-06-11 14:11:15+05:00 | 2 | 1.000000 | 0.000000 | 0.000000 | 0.132075 |
| 2025-06-11 14:11:15+05:00 | 3 | 0.916586 | 0.053407 | 0.000000 | 0.000000 |
| 2025-06-11 14:11:15+05:00 | 1510 | 1.000000 | 0.050717 | 0.380224 | 0.088754 |

| name | type | unit | plain meaning |
|---|---|---|---|
| timestamp | datetime, tz Asia/Karachi | Lahore local time | when the screenshot was taken (from the file name) |
| seg_id | int32 | – | segment id (matches `segments.parquet`) |
| frac_observed | float32 | share of length, 0–1 | part of the segment where a Google line was really seen (tile loaded, inside the image) |
| frac_moderate | float32 | share of length, 0–1 | part drawn yellow/orange |
| frac_heavy | float32 | share of length, 0–1 | part drawn red |
| frac_severe | float32 | share of length, 0–1 | part drawn dark red |

**Units:** all `frac_*` columns are **shares of the segment's full length** (`length_m`), not of the observed part. So they always satisfy `frac_moderate + frac_heavy + frac_severe ≤ frac_observed ≤ 1`.

```
  how the shares of one segment fit together (all are shares of the FULL length):

  |◀──────────────────────── 1.0 = full length ─────────────────────────▶|
  |◀──────────── frac_observed ────────────▶|◀──── unknown ─────────────▶|
  |  free (green)  | moderate | heavy | severe|
```

**Worked example: seg 1 (Wellington Mall → Tufail Road, 208.7 m) at 14:11:15 on 2025-06-11**

```
  frac_observed = 1.00   → we saw the whole road
  frac_moderate = 0.10   → 10% of its length orange   (≈ 21 m)
  frac_heavy    = 0.15   → 15% red                    (≈ 31 m)
  frac_severe   = 0.20   → 20% dark red               (≈ 42 m)
  free (green)  = 1.00 − 0.10 − 0.15 − 0.20 = 0.55   → 55% green (≈ 115 m)
```

**When frac_observed is below 1: seg 0 (Wellington Mall, 535.6 m) at the same time**

```
  frac_observed = 0.68, all colour fractions 0
  → 68% of the road was seen and all of that was green (free = 0.68).
  → the other 32% is UNKNOWN (Google drew no line on that stretch).
    Do NOT assume it is green.
```

Its twin seg 1130 (the other direction, `direction_observed = False`) shows 0.696 observed and no colour: the same shared line, read over a slightly different stretch.

To get a "free share of what we saw": `frac_free / frac_observed` (only where `frac_observed` is large enough, e.g. ≥ 0.5).

**What the numbers look like (all 43.4 million rows):** the median `frac_observed` is about 1.0. 57.8% of rows are fully observed (1.0), 92.6% have `frac_observed ≥ 0.5`, and 5.5% have `frac_observed = 0`, mostly under failed tiles, on blank screenshots, or on minor roads at night (see section 8). Counting only the usable screenshots: 93.1% of cells are ≥ 0.5 and 5.0% are 0. Most rows are fully green: 19.9% have any orange/red/dark red, and 8.1% have any red or dark red. Average congestion (moderate + heavy + severe, usable screenshots) is lowest around 04:00–05:00 (0.008) and highest around 19:00 (0.093).

**The "congested" threshold is not decided yet.** It will be chosen when training the baseline (for example, "congested if `frac_heavy + frac_severe ≥ 0.3` of the observed part"). That is why the raw fractions are kept: any threshold can be applied later.

---

### 4.9 traffic/timestamps.parquet

**In short:** the list of screenshots, one row each, with how much of the picture was lost to failed tiles and how many roads were seen.

**One row = one screenshot that was processed.** 9,476 rows, one per screenshot in the archive (none failed). For which ones to drop, use `clean/screenshot_flags.parquet` (section 4.12).

**Real example rows**

| file | timestamp | failed_tile_frac | n_segments_observed | seconds |
|---|---|---|---|---|
| 2025-06-11_14-11-15.png | 2025-06-11 14:11:15+05:00 | 0.0 | 4471 | 8.3 |
| 2025-06-11_14-13-13.png | 2025-06-11 14:13:13+05:00 | 0.0 | 4461 | 8.7 |
| 2025-06-12_05-00-47.png | 2025-06-12 05:00:47+05:00 | 0.2726 | 1643 | 5.7 |
| 2025-06-12_16-02-15.png | 2025-06-12 16:02:15+05:00 | 0.9990 | 0 | 7.4 |
| 2025-06-16_23-52-55.png | 2025-06-16 23:52:55+05:00 | 0.0 | 4384 | 4.9 |

| name | type | unit | plain meaning |
|---|---|---|---|
| file | text | – | screenshot file name |
| timestamp | datetime, tz Asia/Karachi | Lahore local time | the time of the screenshot. Joins to `timestamp` in the traffic and runs tables. |
| failed_tile_frac | double | 0–1 | share of the whole image covered by failed (grey) map tiles |
| n_segments_observed | int64 | count | how many of the 4,577 segments had `frac_observed ≥ 0.5` |
| seconds | double | seconds | processing time for this image (bookkeeping only; median 5.2 s) |

Use it to:

- **filter bad screenshots**: use `usable` in `clean/screenshot_flags.parquet`, which is based on `n_segments_observed < 1000` (section 4.12);
- **get the real time gaps**. The median is 16.0 minutes, but see below.

**Sampling is not perfectly regular.** On 2025-06-11 the first images are only 2–4 minutes apart (14:11:15, 14:13:13, 14:16:14, 14:18:27, 14:20:45, 14:24:32, 14:28:45, then 14:46:50, 15:02:47, …). Later it settles to about every 16 minutes. **Always use the actual timestamps** rather than assuming a fixed step.

**Gaps in the archive** (no screenshots at all for more than an hour):

| from | to | length | note |
|---|---|---|---|
| 2025-07-09 01:58 | 2025-07-11 20:01 | 2 days 18 h | includes the missing day 2025-07-10 |
| 2025-07-15 18:14 | 2025-07-15 19:53 | 100 min | |
| 2025-08-01 04:26 | 2025-08-13 14:45 | 12 days 10 h | missing days 2025-08-02 to 2025-08-12 |
| 2025-08-16 19:56 | 2025-08-18 13:19 | 1 day 17 h | includes the missing day 2025-08-17 |
| 2025-09-10 17:14 | 2025-09-11 16:44 | 23.5 h | |
| 2025-09-25 18:39 | 2025-09-26 12:59 | 18.3 h | |

---

### 4.10 external/openaq/: PM2.5 air pollution

**In short:** hourly fine-dust readings from 22 low-cost sensors in Lahore. Only 7 are good enough to use. Missing hours stay missing.

PM2.5 is fine dust in the air (particles smaller than 2.5 micrometres), measured in µg/m³ (micrograms per cubic metre). The data comes from **OpenAQ**, an open air-quality platform, which collects readings from **low-cost sensors** run mostly by The Urban Unit (Punjab government) with AirGradient devices.

Source links (also in `health_report.md` and `phase1/external/openaq/README.md`):

- OpenAQ: https://openaq.org
- The public data archive (no key needed): https://openaq-data-archive.s3.amazonaws.com, guide: https://docs.openaq.org/aws/quick-start
- Each sensor's page: `https://explore.openaq.org/locations/<id>`, e.g. Gulberg III: https://explore.openaq.org/locations/4618814

#### pm25_hourly.parquet

**One row = one sensor (location) in one hour.** A complete grid of 22 locations × 3,024 hours (2025-06-11 00:00 to 2025-10-14 23:00) = **66,528 rows**. Hours with no data are kept as rows with `has_data = False`.

**Real example rows**

| location_id | sensor_id | timestamp | timestamp_utc | has_data | pm25 | n_readings | relativehumidity | temperature | pm25_units |
|---|---|---|---|---|---|---|---|---|---|
| 1894641 | 7466365 | 2025-06-11 00:00+05:00 | 2025-06-10 19:00+00:00 | True | 25.85 | 1 | NaN | NaN | µg/m³ |
| 1894641 | 7466365 | 2025-06-11 01:00+05:00 | 2025-06-10 20:00+00:00 | True | 25.54 | 3 | NaN | NaN | µg/m³ |
| 1894641 | 7466365 | 2025-06-11 03:00+05:00 | 2025-06-10 22:00+00:00 | False | NaN | 0 | NaN | NaN | µg/m³ |
| 1894641 | 7466365 | 2025-06-11 06:00+05:00 | 2025-06-11 01:00+00:00 | True | 70.50 | 4 | NaN | NaN | µg/m³ |

| name | type | unit | plain meaning |
|---|---|---|---|
| location_id | int64 | – | the sensor site (matches `locations.csv`) |
| sensor_id | int64 | – | the PM2.5 channel's id at that site (not the same as `sensor_id` in the pm25_zones tables, see 4.14) |
| timestamp | datetime, tz Asia/Karachi | Lahore local time | the **start** of the hour (OpenAQ labels by the end, so this was shifted back by 1 h) |
| timestamp_utc | datetime, UTC | – | the same moment in UTC |
| has_data | bool | – | True = there is a PM2.5 value for this hour |
| pm25 | double | µg/m³ | hourly mean PM2.5. Range 0–453.0, median 47.0, mean 54.3. |
| n_readings | int16 | count | how many raw readings went into the hour (0–4; the Clarity unit reports every 20–30 min) |
| relativehumidity | double | % | humidity measured by the same device (missing for the Clarity unit) |
| temperature | double | °C | temperature measured by the same device (the unit column says `c`) |
| pm25_units, relativehumidity_units, temperature_units | text | – | unit labels: `µg/m³`, `%`, `c`. The last two are None for the Clarity unit (3,024 rows). |

**has_data: every value**

| value | count | meaning |
|---|---|---|
| True | 43,021 | a PM2.5 value exists for that sensor and hour |
| False | 23,507 | the sensor sent nothing that hour (outage). pm25 is NaN. Nothing was filled in. |

Gaps come in **multi-day blocks** (outages), not single scattered hours.

#### locations.csv

**One row = one sensor site.** 22 rows. Columns: `location_id`, `name`, `lat`, `lon` (degrees), `provider`, `owner`, `licence`, `is_reference_monitor`, `instrument`, `pm25_sensor_id`, `first_date`, `last_date` (the sensor's whole life, not just our window), `parameters` (what the site measures, e.g. `pm1,pm25,relativehumidity,temperature`), `hours_in_window`, `pct_missing` (%).

Every value of the categorical columns:

| column | values (count) |
|---|---|
| provider | AirGradient (21), Clarity (1) |
| owner | The Urban Unit (19), Clarity (1), AirGradient (1), "Homer Simpson" (1: the Barki sensor 4515157, a placeholder name entered by whoever registered it) |
| licence | CC BY 4.0 (21), CC0 1.0 (1, Clarity) |
| is_reference_monitor | False (22). There is no official reference-grade monitor in the window. |
| instrument | AirGradient Open Air Generation 1 (O-1PST) (20), Clarity Sensor (1), Unknown AirGradient Sensor (1) |

#### health_report.md

A quality report for every sensor: percentage of hours present, longest gap, odd values, and how its level compares with the city median. Verdict:

- **7 usable** (≥ 75% of hours, no gap > 14 days): Gulberg III (4618814, 97.1%), Model Town (4568423), Johar Town (4566427), Learning Alliance DHA (4527173), Foot & Mouth Disease Research Centre (4527306), Samanabad (4700982), Forman Christian College (4757305).
- **9 limited** (50–75%, or a long gap): usable only for parts of the period.
- **6 not usable** (< 50%).

Neighbouring sensors agree closely (daily correlation 0.97–0.99). Gulberg III is the closest sensor to Kalma Chowk (~0.75 km).

#### raw/

`raw/<location_id>/location-<id>-<YYYYMMDD>.csv.gz`: the original OpenAQ archive files, exactly as downloaded (2,078 files). Keep these untouched. `build_dataset.py` rebuilds everything above from them.

---

### 4.11 The check and log files

**In short:** these files tell you whether the build worked. For the current dataset they all say yes: FINISHED_OK, 0 errors, all checks passed.

They sit at the top of `output2/` (and in `output2/traffic/`):

| file | what it holds | current content |
|---|---|---|
| build_STATUS.txt | first line = one word for the whole build: RUNNING &lt;step&gt;, FINISHED_OK, FINISHED_WITH_ERRORS, FAILED or STOPPED | FINISHED_OK, updated 2026-12-09 18:31:55 |
| build_log.txt | one line per build step, with times | prepare 10:28 → extract done 18:00 → 3 post steps (273 s, 42 s, 66 s) → check → BUILD FINISHED_OK 18:31 |
| check_report.txt | the self-check result (see below) | (a) 395 of 395 identical; (b) 9,476 images, max error 3.08e-7, 0 problems |
| check_per_image.csv | one line per screenshot: `day`, `timestamp`, `max_error` (largest difference between runs and shares), `problem` (empty = none) | 9,476 lines, no problems |
| post_logs/*.txt | the screen output of the three post scripts | – |
| traffic/run_STATUS.txt | first line = one word for the extraction step (table in section 7.4) | FINISHED_OK, 9476/9476 images, 0 errors |
| traffic/run_log.txt | one line per image and event during extraction | END 9476 processed, 0 errors, 27,135 s |
| traffic/run_errors.txt | full details of failed images | does not exist (nothing failed) |
| _reference/traffic/ | per-image share files of 5 days from an earlier run (2025-06-11: 42, 2025-07-14: 89, 2025-08-20: 88, 2025-09-15: 89, 2025-10-14: 87 = 395 files) and their `timestamps.parquet` | used only by check (a) |

**What the self-check tests:**

- **(a) Same as before.** The shares of the 395 reference screenshots must be *identical* to those of an earlier run with the same code. Result: 395 identical, 0 different.
- **(b) Runs agree with shares.** For every one of the 9,476 screenshots, the shares rebuilt from the runs (section 4.16) must equal the stored `frac_*` within 1e-4, and the runs must cover every segment from start to end. Result: largest difference 3.08e-7 (float32 rounding), 0 problems.

There are no Excel/CSV preview copies in `output2`. To look at a table in Excel, export it yourself, e.g. `pd.read_parquet(p).head(5000).to_csv("look.csv")`.

---

### 4.12 clean/: the clean index (screenshot and segment flags)

**In short:** two tables of flags. One says which screenshots to drop (47 blank ones). The other says which segments to always leave out (17). Nothing is deleted from the traffic files.

Built by `phase1/build_clean_index.py`. These two tables **flag** what to leave out. They don't delete or change anything, and every traffic file is still complete. A short how-to is in `clean/README.md`.

**The four rules for using the traffic data:**

```
  1. drop screenshots with usable = False        (screenshot_flags.parquet)
  2. drop segments with always_mask = True       (segment_flags.parquet)
  3. per cell: seen  <=>  frac_observed >= 0.5   (use as the loss mask)
  4. unobserved is UNKNOWN, never "free". Nothing is filled in.
```

#### clean/screenshot_flags.parquet

**One row = one screenshot.** 9,476 rows, one for every row of `timestamps.parquet`, joined on `timestamp`.

**Real example rows**

| timestamp | file | failed_tile_frac | n_segments_observed | mean_frac_observed | is_blank | blank_uncertain | blank_type | is_heavy_failed | usable |
|---|---|---|---|---|---|---|---|---|---|
| 2025-06-11 14:11:15+05:00 | 2025-06-11_14-11-15.png | 0.0000 | 4471 | 0.939 | False | False | ok | False | True |
| 2025-06-12 05:00:47+05:00 | 2025-06-12_05-00-47.png | 0.2726 | 1643 | 0.355 | False | False | ok | True | True |
| 2025-06-12 16:02:15+05:00 | 2025-06-12_16-02-15.png | 0.9990 | 0 | 0.000 | True | False | failed_tiles | True | False |
| 2025-06-17 17:07:02+05:00 | 2025-06-17_17-07-02.png | 0.0000 | 0 | 0.000 | True | False | white_or_unloaded | False | False |
| 2025-08-26 13:53:20+05:00 | 2025-08-26_13-53-20.png | 0.8944 | 855 | 0.182 | True | True | uncertain | True | True |

(`timestamp_utc` is left out above. It is always 5 hours earlier, e.g. 2025-06-11 09:11:15+00:00 for the first row.)

| name | type | unit | plain meaning |
|---|---|---|---|
| timestamp | datetime, tz Asia/Karachi | Lahore local time | screenshot time. Joins to `timestamp` in the traffic tables. |
| timestamp_utc | datetime, UTC | – | the same moment in UTC |
| file | text | – | screenshot file name |
| failed_tile_frac | double | 0–1 | share of the image covered by failed (grey) tiles (copied from `timestamps.parquet`) |
| n_segments_observed | int64 | count | segments with `frac_observed ≥ 0.5` (copied, and re-counted from the traffic files: they match for all 9,476) |
| mean_frac_observed | double | 0–1 | mean `frac_observed` over all 4,577 segments in this screenshot |
| is_blank | bool | – | `n_segments_observed < 1000`: the screenshot shows almost no traffic |
| blank_uncertain | bool | – | blank by the rule above, but it still shows a real amount of traffic (`n_segments_observed ≥ 100`). It is kept usable. |
| blank_type | text | – | why it is blank (see below) |
| is_heavy_failed | bool | – | `failed_tile_frac > 0.2`. **For information only.** Don't drop on it, because the per-cell mask already hides the roads under failed tiles. |
| usable | bool | – | `not is_blank`, or `blank_uncertain`. **Use this to drop screenshots.** |

**blank_type: every value**

| value | count | meaning |
|---|---|---|
| ok | 9,428 | not blank |
| white_or_unloaded | 31 | the screen is white or the map never loaded: no failed tiles detected (`failed_tile_frac = 0`), but no traffic line anywhere. They come in runs: 2025-06-17 (8, evening), 2025-08-19 21:26 to 2025-08-20 01:41 (16 in a row) and 2025-08-26 (7). |
| failed_tiles | 16 | nearly the whole image is failed tiles (`failed_tile_frac` 0.999–1.0), e.g. 2025-06-12 16:02:15 |
| uncertain | 1 | 2025-08-26 13:53:20: 89% failed tiles, but 855 segments are still seen, and those readings look real. Kept `usable = True`. Drop it yourself if you want to be strict. |

**Check.** Every one of the 47 confirmed blanks has `frac_observed = 0` on **all** 4,577 segments (`mean_frac_observed = 0.0`). So nothing readable is thrown away.

**is_blank / blank_uncertain / usable / is_heavy_failed, in counts:** `is_blank` True 48, `blank_uncertain` True 1, so `usable` True 9,429 and False 47. `is_heavy_failed` True 902 (886 of them are usable, typically losing 27% of the image).

#### clean/segment_flags.parquet

**One row = one segment.** 4,577 rows, `seg_id` 0–4576.

**Real example rows**

| seg_id | frac_in_image | n_usable_seen | observed_rate | always_mask | mask_reason |
|---|---|---|---|---|---|
| 0 | 1.000 | 7740 | 0.8209 | False | none |
| 2 | 1.000 | 9404 | 0.9973 | False | none |
| 1102 | 1.000 | 282 | 0.0299 | False | none |
| 348 | 0.000 | 0 | 0.0000 | True | never_in_image |
| 56 | 1.000 | 0 | 0.0000 | True | never_seen |
| 3266 | 1.000 | 16 | 0.0017 | True | rarely_seen |

| name | type | unit | plain meaning |
|---|---|---|---|
| seg_id | int64 | – | segment id |
| frac_in_image | double | 0–1 | share of the segment inside the screenshot (copied from `segments_static.parquet`) |
| n_usable_seen | int64 | count | in how many of the 9,429 usable screenshots the segment had `frac_observed ≥ 0.5` |
| observed_rate | double | 0–1 | `n_usable_seen / 9,429` |
| always_mask | bool | – | True = leave this segment out of training and evaluation altogether |
| mask_reason | text | – | why (see below) |

**mask_reason: every value**

| value | count | segments | meaning |
|---|---|---|---|
| none | 4,560 | all others | not masked |
| never_in_image | 8 | 348, 2563 (Mohlanwal Road); 3808, 3809, 3810, 3945, 3946, 3947 (unnamed tertiary road) | completely outside the screenshot (`frac_in_image = 0`) |
| never_seen | 6 | 349, 2562 (Mohlanwal Road, partly off-image); 56, 2594 (unnamed tertiary); 3051, 3516 (ندیم شہید روڈ, Nadeem Shaheed Road) | inside the image (at least partly) but seen in **0** usable screenshots |
| rarely_seen | 3 | 2151 (7 screenshots), 3458 (10) (Major Mustafa Sabir Shaheed Road); 3266 (16) (Workshop Road) | seen in under 2% of usable screenshots (0.07–0.17%) |

**Check.** `observed_rate` was recomputed over all 9,429 usable screenshots. Exactly these 17 segments are under 2%. No other segment is, so none had to be added. The nearest one is seg 1102 (Model Town Road, 9 m long), at 3.0%, which is not masked. The median `observed_rate` of the other segments is high (seg 2: 99.7%).

---

### 4.13 external/weather/: hourly weather (Open-Meteo, ECMWF IFS)

**In short:** hourly weather for 32 squares (about 8 × 10 km) covering Lahore. Each road is linked to its nearest square. These are model values, not station measurements.

Built by `phase1/build_weather.py`. Source and rerun steps are in `external/weather/README.md`.

- **Source:** Open-Meteo Historical Forecast API (https://historical-forecast-api.open-meteo.com/v1/forecast), model **`ecmwf_ifs`** (ECMWF IFS HRES, a grid of about 9 km), hourly, 2025-06-11 00:00 to 2025-10-14 23:00 Lahore time (3,024 hours). These are **model values**, not station measurements.
- **How the grid cells were found.** We asked the API about 255 points spread over the screenshot area (lon 74.15–74.55, lat 31.35–31.70, every 0.025°). For each point it answers with the centre of the model cell it used. Removing duplicates gave **32 cells**, about 7.8 km (north–south) × 10.2 km (east–west) each. 19 have their centre inside the box, and 13 lie just outside but cover its edges. The road midpoints fall into 17 of the 32. (`_discovery_cells.csv` is the working file from this step; you don't need it.)

```
  lat ↑   (cell centres; * = at least one road segment uses this cell)
  31.74   0      1      2      3
  31.67  4     5      6      7      8
  31.60   9*    10*    11*    12*    13
  31.53    14*    15*    16*    17*
  31.46     18*    19*    20*    21*
  31.39  22    23*    24*    25*    26
  31.32   27     28*    29*    30     31
         74.1 ─────────────────────────────▶ lon 74.6
```

#### external/weather/weather_cells.csv

**One row = one model grid cell.** 32 rows.

| cell_id | lat | lon | elevation | n_query_points | centre_in_bbox |
|---|---|---|---|---|---|
| 15 | 31.528997 | 74.282295 | 215.0 | 11 | True |
| 16 | 31.528997 | 74.389950 | 220.0 | 12 | True |
| 19 | 31.458698 | 74.301080 | 215.0 | 13 | True |
| 0 | 31.739893 | 74.225690 | 211.0 | 1 | False |

| name | type | unit | plain meaning |
|---|---|---|---|
| cell_id | int | – | our id for the cell, 0–31 (numbered north to south, then west to east) |
| lat, lon | float | degrees | centre of the model cell, as returned by Open-Meteo |
| elevation | float | metres | ground height at the cell centre used by Open-Meteo (203–223 m) |
| n_query_points | int | count | how many of the 255 query points fell in this cell (1–14). Low numbers = a cell only touching the box edge. |
| centre_in_bbox | bool | – | True (19) = centre inside lon 74.15–74.55, lat 31.35–31.70. False (13) = an edge cell. |

#### external/weather/weather_hourly.parquet

**One row = one grid cell in one hour.** 32 cells × 3,024 hours = **96,768 rows**. No duplicates.

**Real example rows** (cell 16, central Lahore, covering Gulberg and the DHA side)

| cell_id | timestamp | timestamp_utc | temperature_2m_degC | relative_humidity_2m_pct | precipitation_mm | rain_mm | wind_speed_10m_kmh | wind_direction_10m_deg | cloud_cover_pct | surface_pressure_hPa | boundary_layer_height_m | has_data | has_boundary_layer_height |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 2025-06-11 14:00+05:00 | 2025-06-11 09:00+00:00 | 46.1 | 12 | 0.0 | 0.0 | 3.3 | 279 | 1 | 973.8 | 4085.0 | True | True |
| 16 | 2025-06-22 03:00+05:00 | 2025-06-21 22:00+00:00 | 27.5 | 86 | 8.8 | 8.8 | 16.2 | 341 | 100 | 974.4 | 245.0 | True | True |
| 16 | 2025-09-18 05:00+05:00 | 2025-09-18 00:00+00:00 | 25.7 | 88 | 0.0 | 0.0 | 10.3 | 79 | 0 | 979.9 | NaN | True | False |

The first row is a 46 °C June afternoon with a very deep mixed layer (4 km), and the second is a monsoon storm at night.

| name | type | unit | plain meaning |
|---|---|---|---|
| cell_id | int64 | – | grid cell (matches `weather_cells.csv`) |
| timestamp | datetime, tz Asia/Karachi | Lahore local time | the hour. Open-Meteo gives instantaneous values at this time, and rain/precipitation as the total of the **preceding** hour. |
| timestamp_utc | datetime, UTC | – | the same moment in UTC |
| temperature_2m_degC | double | °C | air temperature 2 m above ground (16.5–47.4) |
| relative_humidity_2m_pct | int64 | % | relative humidity at 2 m (10–100) |
| precipitation_mm | double | mm | total precipitation (rain, showers, snow) in the preceding hour (0–29.7) |
| rain_mm | double | mm | liquid rain only, preceding hour. In Lahore in summer it is almost always equal to precipitation. |
| wind_speed_10m_kmh | double | km/h | wind speed 10 m above ground (0–32.8) |
| wind_direction_10m_deg | int64 | degrees | the direction the wind comes **from**: 0/360 = north, 90 = east, 180 = south, 270 = west |
| cloud_cover_pct | int64 | % | share of the sky covered by cloud (0–100) |
| surface_pressure_hPa | double | hPa | air pressure at ground level, not sea level (967–993; Lahore is about 210 m up) |
| boundary_layer_height_m | double | m | height of the lowest, well-mixed layer of air (10–5,050). A low layer traps pollution near the ground, so it matters for PM2.5. |
| has_data | bool | – | all 8 core variables (all except boundary_layer_height) are present. **True for every row.** |
| has_boundary_layer_height | bool | – | boundary_layer_height is present |

Units are also listed in `weather_units.csv` (variable, column, unit).

**has_data: every value.** True for all 96,768 rows. (False would mean a core variable is missing; it never happens.)

**has_boundary_layer_height: every value**

| value | count | meaning |
|---|---|---|
| True | 81,024 | value present |
| False | 15,744 | missing at the source for **2025-09-18 05:00 to 2025-10-08 16:00** (492 hours) in every cell. It is a gap in Open-Meteo's archive. We left it as NaN (not filled in). |

The other 8 variables have **no missing values**.

#### external/weather/segment_to_weather_cell.parquet

**One row = one segment.** 4,577 rows. Each segment gets the grid cell whose **centre is nearest to the segment's midpoint** (`mid_lat`, `mid_lon`). Because the model grid is not a perfect rectangle, "nearest centre" is used instead of "inside the box".

| seg_id | cell_id | distance_km |
|---|---|---|
| 0 | 16 | 1.563 |
| 1 | 16 | 1.688 |
| 2 | 10 | 5.075 |

| name | type | unit | plain meaning |
|---|---|---|---|
| seg_id | int64 | – | segment id |
| cell_id | int16 | – | the weather cell to use for this road |
| distance_km | double | km | straight-line distance from the segment midpoint to the cell centre (0.09–5.85, median 3.6) |

Segments per cell: 15 → 788, 19 → 734, 16 → 725, 11 → 495, 20 → 494, 10 → 406, 24 → 264, 23 → 246, 12 → 159, 18 → 148, 17 → 36, 25 → 22, 28 → 22, 9 → 13, 21 → 13, 29 → 11, 14 → 1.

```python
w   = pd.read_parquet(r"...\phase1\output2\external\weather\weather_hourly.parquet")
s2c = pd.read_parquet(r"...\phase1\output2\external\weather\segment_to_weather_cell.parquet")
# weather for each traffic row: match the road to its cell, and the screenshot to its hour
day = day.merge(s2c[["seg_id", "cell_id"]], on="seg_id")
day["hour"] = day.timestamp.dt.floor("h")
day = day.merge(w, left_on=["cell_id", "hour"], right_on=["cell_id", "timestamp"], suffixes=("", "_w"))
```

---

### 4.14 external/pm25_zones/segment_to_sensor.parquet: which roads are near which sensor

**In short:** for each of the 7 usable PM2.5 sensors, the list of roads within 1.5 km and within 2.5 km of it.

Built by `phase1/build_pm25_zones.py`, together with 4.15. Uses the **7 usable** PM2.5 sensors from `health_report.md`. In these tables `sensor_id` is the **OpenAQ location id**, i.e. `location_id` in `locations.csv` and `pm25_hourly.parquet`. It is not the PM2.5 channel number that `pm25_hourly.parquet` calls `sensor_id`.

**One row = one road segment whose midpoint lies within `radius_km` of a sensor.** 2,069 rows. There are two radius bands, 1.5 km (539 rows) and 2.5 km (1,530 rows). A segment within 1.5 km is listed **in both bands**, so pick one with `radius_km == 1.5` or `radius_km == 2.5`.

```
            2.5 km band (all rows with radius_km = 2.5)
         .  -  ~  -  .
      '   1.5 km band   '        ● sensor
     /   .  - ~ -  .     \       ─ road segment, counted if its
    |   /     ●     \     |        MIDPOINT (x) is inside the circle
    |   \  ──x──    /     |
     \   ' - _ _ - '   ──x──     ← in the 2.5 km band only
      ' .           . '
```

**Real example rows**

| sensor_id | seg_id | distance_km | radius_km | always_mask | (road name, for reading only) |
|---|---|---|---|---|---|
| 4618814 | 549 | 0.0740 | 1.5 | False | Main Boulevard Gulberg; Ali Zaib Road |
| 4618814 | 549 | 0.0740 | 2.5 | False | (same row in the 2.5 km band) |
| 4757305 | 549 | 1.5451 | 2.5 | False | (the same road is also 1.5 km from Forman Christian College) |
| 4618814 | 60 | 0.4375 | 1.5 | False | Gaddafi Stadium Roundabout |
| 4757305 | 60 | 1.1293 | 1.5 | False | (overlap: in both 1.5 km zones) |

| name | type | unit | plain meaning |
|---|---|---|---|
| sensor_id | int64 | – | OpenAQ location id of the sensor |
| seg_id | int64 | – | segment id |
| distance_km | double | km | straight-line distance from the sensor to the segment's midpoint |
| radius_km | double | km | which band this row belongs to: 1.5 or 2.5 (both values are explained above) |
| always_mask | bool | – | copied from `segment_flags.parquet`. Only 2 rows are True (segs 3051, 3516, in Samanabad's 2.5 km band), and they are left out of 4.15. |

**Segments per sensor**

| sensor_id | name | within 1.5 km | within 2.5 km |
|---|---|---|---|
| 4618814 | Gulberg III | 105 | 274 |
| 4568423 | Model Town | 59 | 216 |
| 4566427 | Johar Town | 78 | 247 |
| 4527173 | Learning Alliance Intl. DHA | 40 | 146 |
| 4527306 | Foot & Mouth Disease Research Centre | 74 | 139 |
| 4700982 | Samanabad | 71 | 227 (2 masked) |
| 4757305 | Forman Christian College | 112 | 281 |

**Overlaps.** If two zones overlap, the segment gets one row per sensor. At 1.5 km, 54 segments are in two zones: 35 shared by Gulberg III and Forman Christian College (the two sensors are 1.50 km apart), and 19 shared by the two DHA-side sensors 4527173 and 4527306 (1.13 km apart). Their zone values in 4.15 are therefore **not independent**. At 2.5 km, 379 segments are in more than one zone.

---

### 4.15 external/pm25_zones/zone_hourly.parquet: pollution and nearby traffic, per sensor and hour

**In short:** one row per sensor per hour. It puts the sensor's PM2.5 next to a summary of the traffic on the roads around it and the weather. Traffic is averaged *up* to the sensor; pollution is never copied *down* to roads.

**One row = one PM2.5 sensor in one hour.** 7 sensors × 3,024 hours (2025-06-11 00:00 to 2025-10-14 23:00) = **21,168 rows**. No duplicates. Every hour is a row, even when data is missing.

What goes into one row:

```
   sensor 4618814 (Gulberg III), hour 17:00–18:00
   ├── PM2.5, humidity, temperature   ← the sensor itself (pm25_hourly.parquet, unchanged)
   ├── traffic summary                ← the 105 roads within 1.5 km × the usable screenshots
   │                                     taken in 17:00–17:59, AVERAGED UP into one number
   └── weather                        ← the grid cell nearest the sensor (cell 16)
```

**Traffic is averaged up to the sensor, never pollution broadcast down to roads** (see section 8, item 17). Only usable screenshots, non-masked segments and cells with `frac_observed ≥ 0.5` count toward the traffic numbers.

**Real example rows** (some columns left out, see the full list below)

| sensor_id | sensor_name | timestamp | pm25_ugm3 | has_pm25 | sensor_relativehumidity_pct | n_screenshots | n_segments_in_zone | n_cells_observed | mean_frac_observed | congestion_score | congested_length_share | traffic_flag | weather_cell_id | temperature_2m_degC | rain_mm | boundary_layer_height_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4618814 | Gulberg III | 2025-07-15 17:00+05:00 | 40.28 | True | 59.97 | 4 | 105 | 420 | 0.956 | 0.0524 | 0.0283 | ok | 16 | 26.8 | 1.3 | 125.0 |
| 4618814 | Gulberg III | 2025-07-15 18:00+05:00 | 21.19 | True | 59.24 | 1 | 105 | 105 | 0.955 | 0.0523 | 0.0366 | ok | 16 | 28.4 | 0.0 | 270.0 |
| 4527173 | Learning Alliance Intl. DHA | 2025-06-11 00:00+05:00 | 35.14 | True | 28.51 | 0 | 40 | 0 | NaN | NaN | NaN | no_usable_screenshot | 16 | 35.7 | 0.0 | 175.0 |

Row 2 has only 1 screenshot because of the archive gap 18:14 → 19:53 that day. Row 3 is before the first screenshot of the archive (2025-06-11 14:11). Its traffic is NaN, **not 0**.

| name | type | unit | plain meaning |
|---|---|---|---|
| sensor_id | int64 | – | OpenAQ location id (see 4.14) |
| sensor_name | text | – | sensor site name from `locations.csv` |
| timestamp | datetime, tz Asia/Karachi | Lahore local time | **start** of the hour. Screenshots from hh:00:00 to hh:59:59 belong to it. |
| timestamp_utc | datetime, UTC | – | the same moment in UTC |
| pm25_ugm3 | double | µg/m³ | the sensor's hourly PM2.5 (identical to `pm25_hourly.pm25`) |
| has_pm25 | bool | – | True = a PM2.5 value exists for this hour |
| pm25_n_readings | int16 | count | raw readings behind the hourly value (always 0 or 1 for these AirGradient sensors) |
| sensor_relativehumidity_pct | double | % | humidity measured **by the sensor itself**. Use it for humidity correction. |
| sensor_temperature_degC | double | °C | temperature measured by the sensor itself (inside the device housing, so it can differ from the model air temperature) |
| n_screenshots | int16 | count | how many **usable** screenshots were taken in this hour (0–8, usually 3–4) |
| n_segments_in_zone | int16 | count | non-masked segments within 1.5 km (constant per sensor, 40–112) |
| n_cells | int32 | count | (segment, screenshot) pairs in the hour = `n_segments_in_zone × n_screenshots` |
| n_cells_observed | int32 | count | how many of those had `frac_observed ≥ 0.5`. These are the only ones used below. |
| mean_frac_observed | double | 0–1 | mean `frac_observed` over **all** `n_cells` (unobserved included). Low = the zone was poorly seen this hour. |
| congestion_score | double | 0–1 | mean over observed cells of `(moderate + 2·heavy + 3·severe) / (3·observed)`. 0 = everything seen is green, 1 = everything seen is dark red. Observed range 0–0.27. |
| congested_length_share | double | 0–1 | `Σ (heavy + severe)·length_m / Σ observed·length_m` over observed cells: the share of the seen road length that is red or dark red, with long roads counting more |
| has_traffic | bool | – | `traffic_flag == "ok"` |
| traffic_flag | text | – | whether the traffic numbers exist (see below) |
| weather_cell_id | int64 | – | weather cell nearest the sensor (4618814, 4527173, 4527306 → 16; 4568423, 4566427 → 19; 4700982, 4757305 → 15) |
| weather_cell_distance_km | double | km | sensor to that cell's centre (1.9–5.5) |
| temperature_2m_degC, relative_humidity_2m_pct, precipitation_mm, rain_mm, wind_speed_10m_kmh, wind_direction_10m_deg, cloud_cover_pct, surface_pressure_hPa, boundary_layer_height_m, weather_has_data, has_boundary_layer_height | | | the weather of that cell and hour, exactly as in 4.13 (same units; `weather_has_data` = `has_data` there) |

**traffic_flag: every value**

| value | count | meaning | traffic columns |
|---|---|---|---|
| ok | 17,912 | at least one usable screenshot, and at least one zone road seen | filled |
| no_usable_screenshot | 3,227 | no usable screenshot in this hour: before the archive starts, missing days, archive gaps, blank screenshots | NaN (never 0) |
| no_observed_segment | 29 | there were screenshots, but none of the zone's roads was seen (e.g. failed tiles over that part of the city) | `congestion_score`, `congested_length_share` NaN. `mean_frac_observed` is 0. |

**has_traffic: every value.** True 17,912 (= `traffic_flag` ok). False 3,256 (the other two flags).

**has_pm25: every value.** True 19,001. False 2,167 (sensor outage, pm25 NaN, nothing filled). Hours with **both** PM2.5 and traffic: Gulberg III 2,469, Johar Town 2,374, Model Town 2,368, 4527173 2,363, 4527306 2,293, Samanabad 2,207, Forman Christian College 2,028.

**Choices and caveats** (also in `pm25_zones/README.md`):

- **1.5 km is a modelling choice.** It is about the local area a street-level sensor responds to, and it keeps the zones mostly apart. To test whether results depend on it, rebuild the traffic summary from `segment_to_sensor` with `radius_km == 2.5`.
- Low-cost sensors **overread in humid air** (section 8, item 18).
- A link between congestion and PM2.5 is an **association, not causation** (section 8, item 16). Boundary-layer height, wind and rain move PM2.5 strongly, and they are included so that you can control for them.
- `congestion_score` is built from Google's relative colours. It is not a vehicle count or an emission estimate.

### 4.16 traffic_runs/runs_&lt;day&gt;.parquet: where along each road the colours were

**In short:** the traffic table says *how much* of a road was each colour. This table says *where*: "dark red from 61 m to 90 m after the start of segment 2". It comes from the same reading of the same screenshot, so the two always agree.

Both tables come from **the same reading of the same screenshot**. `extract_runs.py` reads each image once, computes the colour levels once, and writes the shares to `traffic/` and the runs to `traffic_runs/`. There is also a `README.md` in `output2/traffic_runs/`.

- **traffic_runs/&lt;day&gt;/&lt;YYYY-MM-DD_HH-MM-SS&gt;.parquet**: one file per screenshot. The image-level info (file name, failed-tile share, number of runs, self-check error) is stored inside the file as metadata.
- **traffic_runs/runs_&lt;day&gt;.parquet**: all screenshots of one day stacked together. **Use these.**

Both are compressed with zstd. `pd.read_parquet` reads them as usual.

**One row = one run**: a stretch of one segment, in one screenshot, where Google drew one colour level without a break.

Every segment gets runs in every screenshot, **including the green and the unknown stretches**. So the runs of one segment at one time cover it completely, from 0 m to its full length, with no gaps and no overlaps. Two neighbouring runs never have the same level: equal neighbours are merged, also where the segment passes from one OSM piece to the next.

```
  segment 2 (Katchery Road, 216.8 m, one-way), screenshot 2025-06-11 14:11:15

  driving direction  ───────────────────────────────────────────────▶
  start                                                            end
  |======= free (green) =======|## severe ##|======== free (green) ========|
  0 m                       61.3 m        90.0 m                      216.8 m
       run 0, level 1             run 1, level 4        run 2, level 1

  severe length = 90.0 − 61.3 = 28.6 m  →  28.6 / 216.8 = 0.132 = frac_severe in section 4.8
```

**Real example rows** (2025-06-11 14:11:15, the first screenshot):

| timestamp | seg_id | run | from_m | to_m | from_frac | to_frac | level |
|---|---|---|---|---|---|---|---|
| 2025-06-11 14:11:15+05:00 | 1 | 0 | 0.00 | 24.34 | 0.0000 | 0.1166 | 1 |
| 2025-06-11 14:11:15+05:00 | 1 | 1 | 24.34 | 54.91 | 0.1166 | 0.2631 | 3 |
| 2025-06-11 14:11:15+05:00 | 1 | 2 | 54.91 | 96.93 | 0.2631 | 0.4645 | 4 |
| 2025-06-11 14:11:15+05:00 | 1 | 3 | 96.93 | 120.14 | 0.4645 | 0.5756 | 1 |
| 2025-06-11 14:11:15+05:00 | 1 | 4 | 120.14 | 141.22 | 0.5756 | 0.6767 | 2 |
| 2025-06-11 14:11:15+05:00 | 1 | 5 | 141.22 | 208.71 | 0.6767 | 1.0000 | 1 |
| 2025-06-11 14:11:15+05:00 | 2 | 0 | 0.00 | 61.35 | 0.0000 | 0.2830 | 1 |
| 2025-06-11 14:11:15+05:00 | 2 | 1 | 61.35 | 89.98 | 0.2830 | 0.4151 | 4 |
| 2025-06-11 14:11:15+05:00 | 2 | 2 | 89.98 | 216.76 | 0.4151 | 1.0000 | 1 |

Segment 1 is the worked example of section 4.8: its 20% dark red is the single stretch from 54.9 m to 96.9 m, right behind 30.6 m of red.

| name | type | unit | plain meaning |
|---|---|---|---|
| timestamp | datetime, tz Asia/Karachi | Lahore local time | when the screenshot was taken. The same values as `timestamp` in the traffic table. |
| seg_id | int32 | – | segment id (matches `segments.parquet`) |
| run | int16 | – | order of the run along the segment: 0 is the first run after the segment's start, in the direction of travel |
| from_m | float32 | metres | where the run begins, measured from the segment's start in the direction of travel |
| to_m | float32 | metres | where the run ends, measured the same way. The last run of a segment ends at the segment's length. |
| from_frac | float32 | 0–1 | `from_m` divided by the segment's length |
| to_frac | float32 | 0–1 | `to_m` divided by the segment's length |
| level | int8 | – | colour level of the run (table below) |

The segment length is the sum of `length_m` in `segment_parts.parquet` for that segment. `length_m` in `segments.parquet` is the same number rounded to 0.1 m.

#### level: every value

| level | Google colour | plain meaning |
|---|---|---|
| 0 | none | **unknown**: no Google line was seen there, the map tile failed to load, or the road runs outside the screenshot. Not free: we don't know. |
| 1 | green | free: moving normally |
| 2 | yellow / orange | moderate: somewhat slow |
| 3 | red | heavy: slow |
| 4 | dark red | severe: very slow, nearly stopped |

**These are Google's map states, not measured speeds** (see "Colour levels" in section 1). Nothing is filled in: unknown stretches stay 0, and roads under failed tiles are 0.

#### Direction: what "start" means

Each segment is one direction of travel (section 1), and "start" is where traffic enters it. For a two-way road the two directions are two segments, and each is measured from its own start, so 30 m on segment 0 and 30 m on its twin seg 1130 are at different places. The ends are `start_node` and `end_node` in `segments.parquet`, and the `geometry_wkt` line runs from start to end.

How the order was worked out (from the code, then checked against the map):

- In `segment_parts.parquet` the pieces of a segment are listed in driving order (`part` 0, 1, …), and `frac_from`/`frac_to` are measured along each OSM piece in its own driving direction.
- Google draws one line per road piece (or one per direction). When a piece drives against the drawing direction of its line, the extraction already reads that line backwards. So the colour samples of every piece come out in driving order, and the pieces are simply joined by `part`.
- Check against the map: for all 4,267 segments longer than 10 pixels, the first colour sample lies at the segment's start (median 0.5 px away) and never at its end. The 13 loops (roundabouts, start = end) were checked with the point a quarter of the way along instead: all 4,085 segments where that test can tell the two directions apart pass.

#### How it matches the traffic table

For every segment and screenshot, adding up run lengths gives back the shares of section 4.8:

```
frac_observed = (length of runs with level > 0) / segment length
frac_moderate = (length of runs with level 2)  / segment length
frac_heavy    = (length of runs with level 3)  / segment length
frac_severe   = (length of runs with level 4)  / segment length
```

This is checked **for every image while it is extracted**: an image whose runs disagree by more than 1e-4 is logged as failed, not written. It was checked once more over all 9,476 images at the end of the build (`output2/check_report.txt`, section 4.11): the largest difference was 3.08e-7, which is float32 rounding.

**Resolution.** The colour is read about every pixel along the drawn line, and one pixel is about 4 m. So run ends are accurate to roughly ±4 m. Very short specks were already removed by the cleaning rules of the extraction, which are the same as for the traffic table.

#### Joining

- `seg_id` → `segments.parquet` and every other per-segment table.
- (`timestamp`, `seg_id`) → `traffic_<day>.parquet`. `timestamp` → `timestamps.parquet` and `clean/screenshot_flags.parquet` (drop `usable = False`).
- To draw a run on the map, cut the segment's `geometry_wkt` line between `from_frac` and `to_frac`, for example with `shapely.ops.substring(line, from_frac, to_frac, normalized=True)`.

#### Example: where along segment X was it dark red at time T?

```python
import pandas as pd

R = r"G:\My Drive\MS AI\Semester_3\DLforTimeSpaceGraph\project\project\phase1\output2"
runs = pd.read_parquet(rf"{R}\traffic_runs\runs_2025-06-11.parquet")

T = pd.Timestamp("2025-06-11 14:11:15", tz="Asia/Karachi")
X = 2
r = runs[(runs.seg_id == X) & (runs.timestamp == T)]
print(r[["run", "from_m", "to_m", "level"]].to_string(index=False))
print(r[r.level == 4][["from_m", "to_m"]].to_string(index=False))   # the dark-red stretches

# the same share as frac_severe in the traffic table
L = r.to_m.max()
print(round(((r.to_m - r.from_m)[r.level == 4]).sum() / L, 3))
```

Output:

```
 run    from_m       to_m  level
   0  0.000000  61.346989      1
   1 61.346989  89.975586      4
   2 89.975586 216.759369      1
   from_m      to_m
61.346989 89.975586
0.132
```

**Size.** 117,500,358 rows in total, about 2.7 runs per segment per screenshot (for example 502,170 rows for the 42 screenshots of 2025-06-11, i.e. about 12,000 per screenshot). The 113 `runs_<day>.parquet` files take about 0.97 GB on disk; the per-image files take more.

---

## 5. How the tables connect, plus a tested loading script

**In short:** join on `seg_id` for "which road" and on `timestamp` for "when". For weather and PM2.5, round the time down to the hour first. Then reshape the traffic into a time × roads × features array.

### The keys

```
  segments.parquet ──seg_id──┬── segments_static.parquet   (seg_id, 1:1)
     (4,577 rows)            ├── segment_parts.parquet     (seg_id, 1:many)
                             ├── adjacency.parquet         (src = seg_id, dst = seg_id)
                             ├── edge_index.npy            (row 0 = src, row 1 = dst)
                             ├── traffic_<day>.parquet     (seg_id, many rows per segment)
                             └── runs_<day>.parquet        (seg_id, several runs per segment and screenshot)

  traffic_<day>.parquet ──(timestamp, seg_id)── runs_<day>.parquet   (1 row : 1 or more runs)

  timestamps.parquet ──timestamp── traffic_<day>.parquet   (1 screenshot : 4,577 rows)
  clean/screenshot_flags.parquet ──timestamp──┘            (1:1 with timestamps.parquet)
  clean/segment_flags.parquet ──seg_id── segments.parquet  (1:1)

  segments.parquet ──seg_id── segment_to_weather_cell ──cell_id── weather_hourly (cell_id, hour)
                                                      └─cell_id── weather_cells.csv

  locations.csv ──location_id── pm25_hourly.parquet
       └──location_id = sensor_id── segment_to_sensor ──seg_id── segments.parquet
                                     zone_hourly (sensor_id, hour): PM2.5 + zone traffic + weather
```

- **`seg_id`** is the same everywhere. It is also the row/column index in `A` and the node index in `edge_index`, because ids run 0 to 4576 with no gaps.
- **`timestamp`** (tz-aware, Asia/Karachi) links the traffic rows to `timestamps.parquet`. A plain `merge(on="timestamp")` works (we tested it).
- **hour** (`timestamp.dt.floor("h")`) links a screenshot to the hourly weather and PM2.5 tables.

### Tested script: build X (T × N × C) and edge_index

This was run on 2025-06-11 and printed the output shown below.

```python
import os
import numpy as np
import pandas as pd

ROOT = r"G:\My Drive\MS AI\Semester_3\DLforTimeSpaceGraph\project\project"   # change to your copy
GRAPH = os.path.join(ROOT, "phase1", "output2", "graph")
TRAFFIC = os.path.join(ROOT, "phase1", "output2", "traffic")

# 1. the road list (graph nodes) and per-road static extras
roads = pd.read_parquet(os.path.join(GRAPH, "segments.parquet"))          # 4,577 rows, seg_id 0..4576
static = pd.read_parquet(os.path.join(GRAPH, "segments_static.parquet"))  # same seg_ids
roads = roads.merge(static, on="seg_id")
N = len(roads)

# 2. the connections (graph edges)
adj = pd.read_parquet(os.path.join(GRAPH, "adjacency.parquet"))           # src -> dst, both are seg_ids
edge_index = np.load(os.path.join(GRAPH, "edge_index.npy"))               # shape (2, 8031), same as adj
assert (edge_index[0] == adj.src.values).all() and (edge_index[1] == adj.dst.values).all()

# optional: a dense adjacency matrix A[i, j] = 1 if traffic can drive from road i into road j
A = np.zeros((N, N), dtype=np.float32)
A[adj.src.values, adj.dst.values] = 1.0

# 3. one day of traffic (long format: one row per screenshot x road)
day = pd.read_parquet(os.path.join(TRAFFIC, "traffic_2025-06-11.parquet"))
day["frac_free"] = day.frac_observed - day.frac_moderate - day.frac_heavy - day.frac_severe

# 4. reshape to a T x N x C array (time x roads x features)
features = ["frac_observed", "frac_free", "frac_moderate", "frac_heavy", "frac_severe"]
day = day.sort_values(["timestamp", "seg_id"])
t_idx, times = pd.factorize(day.timestamp)               # times = real screenshot times (NOT evenly spaced)
X = np.full((len(times), N, len(features)), np.nan, dtype=np.float32)
X[t_idx, day.seg_id.values, :] = day[features].values

# mask: True where we actually saw at least half of the road
mask = X[..., 0] >= 0.5

print("X:", X.shape, " edge_index:", edge_index.shape, " A:", A.shape, " A.sum():", int(A.sum()))
print("first time:", times[0], " last:", times[-1])
print("road 1 at first time:", dict(zip(features, X[0, 1].round(3))))
print("share of (time, road) cells observed:", round(float(mask.mean()), 3))
```

Output:

```
X: (42, 4577, 5)  edge_index: (2, 8031)  A: (4577, 4577)  A.sum(): 8031
first time: 2025-06-11 14:11:15+05:00  last: 2025-06-11 23:54:13+05:00
road 1 at first time: {'frac_observed': 1.0, 'frac_free': 0.551, 'frac_moderate': 0.101, 'frac_heavy': 0.146, 'frac_severe': 0.201}
share of (time, road) cells observed: 0.917
```

(The output was first produced on the earlier copy of the data. The shares in `output2` are identical on this day (section 4.11), so the output is the same.)

Tips:

- For **several days**, load each `traffic_<day>.parquet` and `pd.concat` them before step 4. Drop the screenshots with `usable = False` in `clean/screenshot_flags.parquet` first.
- Use `mask` in your loss, so the model is never trained to predict an unknown value. Don't fill the unknown values with 0 or "free".
- Static road features for a model: `road_type` (one-hot), `length_m`, `bridge`, `tunnel`, `oneway`, `direction_observed`, `frac_in_image`. `lanes` and `maxspeed` are mostly missing, so add a "missing" flag if you use them.
- Drop or mask the 17 segments with `always_mask = True` in `clean/segment_flags.parquet` (this includes the 8 with `frac_in_image == 0`).

---

## 6. Still planned

The weather, the clean index, the PM2.5 link tables and the runs are all built (sections 4.12–4.16). One item is still open:

- **Rain cross-check against Lahore airport.** Compare the Open-Meteo rain with the hourly **METAR** reports (standard airport weather reports) of Allama Iqbal International Airport (code **OPLA**), to check that the model's rain matches what was observed. This hasn't been done yet.

---

## 7. Building the dataset yourself (build_all.py)

**In short:** one command, `python phase1\build_all.py D:\Lahore\Images\PNG --workers 2`, builds all of `output2/`. It takes about 8 hours, can be stopped and resumed, and writes a one-word status file. You only need this to rebuild or repair the data.

### 7.1 What you need

- The external drive with `D:\Lahore\Images\PNG\` plugged in (one sub-folder per day).
- **`sample_dataset\2025-06-11\` in the project.** The extractor reads 6 reference screenshots from it (they are used to measure where Google draws each road line, whenever the static line tables have to be built). Don't delete or move it.
- Python with: pandas, pyarrow, numpy, opencv-python, scikit-image, scipy, osmnx, geopandas, psutil.
- **Memory: at most 2 workers on this laptop.** It has 7.7 GB of RAM, and each worker needs about 1.3–1.6 GB (the last build peaked at 1.59 GB per worker). A *worker* is one process that reads one screenshot at a time.
- **Disk: keep about 6–8 GB free on C:.** The output folder is on Google Drive (G:), and Google Drive caches files on C:. Windows' temp files live there too. A full C: makes every write fail (this happened once: 8 images failed with "No space left on device"). The run stops by itself (FATAL, resumable) when less than 0.5 GB is left, and won't start below 1 GB.
- **Keep the laptop plugged in and awake.** The script asks Windows not to sleep, but closing the lid or running out of battery still stops it.

### 7.2 Start

Open PowerShell and run:

```
cd "G:\My Drive\MS AI\Semester_3\DLforTimeSpaceGraph\project\project"
python phase1\build_all.py D:\Lahore\Images\PNG --workers 2
```

It runs four steps, one after the other:

```
  1. prepare ──▶ 2. extract (long: ~7.5 h) ──▶ 3. post (~6 min) ──▶ 4. check (~25 min)
```

1. **prepare**: checks that `output2\graph\`, `output2\external\openaq\` and `output2\external\weather\raw\` are there. These are the frozen graph and the downloaded inputs. Nothing is rebuilt. (If one were missing, it would try to copy it from the old `phase1\output\` folder, which is now archived offline. So keep these three folders.)
2. **extract**: runs `run_full.py --what both`. Each screenshot is read once, and two files are written for it: the shares (`output2\traffic\`, section 4.8) and the runs (`output2\traffic_runs\`, section 4.16). This is the long step.
3. **post**: rebuilds the clean index, the weather tables (from the saved raw downloads, no internet needed) and the PM2.5 zone tables from `output2\` (`build_clean_index.py`, `build_weather.py --offline`, `build_pm25_zones.py`, each with `--root phase1\output2`).
4. **check**: (a) the shares must be identical to the reference copy of 5 days in `output2\_reference\traffic\`; (b) for every screenshot, the runs must add up to the shares (within 1e-4) and cover every segment from start to end. The result goes to `output2\check_report.txt`, with one line per screenshot in `output2\check_per_image.csv` (section 4.11).

**The last build (2026-12-09):** started 10:28, extraction finished 18:00 (27,135 s ≈ 7.5 h, 2.9 s per image overall with 2 workers), post steps 6 minutes, check finished 18:31. FINISHED_OK, 9,476 images, 0 errors.

**Other options:**

| option | what it does |
|---|---|
| `--workers N` | number of parallel workers (default 2; don't go above 2 on this laptop) |
| `--days 2025-07-09 2025-07-11` | process only these days (for tests; the post steps then see only these days) |
| `--timeout 10` | minutes allowed per image before it is stopped and retried (default 10) |
| `--out DIR` | build into another folder instead of `phase1\output2` |
| `--post-only` | skip the extraction: run only steps 3 and 4 |
| `--check-only` | run only step 4 |

`build_all.py` never writes into `phase1\output`.

### 7.3 Resume and stop

- **Resume:** run **exactly the same command** again. A screenshot is skipped only when **both** of its files (shares and runs) exist. Images that failed before are tried again. Half-written files are cleaned up automatically, because every file is written to a `.tmp` file first and then renamed.
- **Only the post and check steps** (for example after fixing a problem in step 3): `python phase1\build_all.py --post-only`.
- **Only the check:** `python phase1\build_all.py --check-only`.
- **Stop:** press **Ctrl+C**. The run logs "STOPPED by user" and stops the workers. Nothing half-written is kept.
- If the extraction finishes with errors (exit code 2), the post steps are **not** run. Read `output2\traffic\run_errors.txt`, fix the cause, and run the same command again.

### 7.4 How to tell what's happening

**Two status files.** Each has a single word on its first line:

- `phase1\output2\build_STATUS.txt`: the whole build. RUNNING &lt;step&gt; (e.g. RUNNING extract), FINISHED_OK, FINISHED_WITH_ERRORS, FAILED or STOPPED.
- `phase1\output2\traffic\run_STATUS.txt`: the extraction step only. Updated every 50 images and at the end.

| first line | meaning | what to do |
|---|---|---|
| RUNNING | working (shows images done, errors, seconds per image, ETA = estimated time left) | nothing. If the "updated" time is hours old and the terminal is gone, the run died: rerun the command. |
| FINISHED_OK | every image processed, 0 errors (and, in build_STATUS, all checks passed) | done |
| FINISHED_WITH_ERRORS | finished, but some images failed | read `run_errors.txt`, fix the cause if there is one, then run the same command again to retry only the failed ones. Truly broken screenshots will keep failing, and that is fine. |
| FAILED | the run stopped because of a serious problem (FATAL), or a post step or the check failed | read the message (also on screen and in the log), fix the cause, then rerun the same command (or `--post-only`) |
| STOPPED | you pressed Ctrl+C | rerun when ready |

**Log files.**

- `output2\build_log.txt`: one line per build step.
- `output2\traffic\run_log.txt`: one line per event: `START` (how many images are done and to do, free disk space), one line per image (`9474/9476 2025-10-14_22-47-05.png 4.8 s (peak 1.59 GB) | 2.9 s/img overall, ETA 0.0 h, errors 0`), `DAY … combined` when a day's file is written, `ERROR` / `TIMEOUT` lines, `HEARTBEAT` if nothing finished for 5 minutes, `!!! WORKER PROCESS DIED` (the pool of workers is rebuilt and the image retried), `FATAL` and `END`.
- `output2\traffic\run_errors.txt`: the full technical details (traceback) of every failed image. It only exists if something failed.
- `output2\post_logs\<script>.txt`: the screen output of each post step.

**Exit codes** (the number the command returns when it ends):

| code | meaning |
|---|---|
| 0 | all fine (FINISHED_OK) |
| 1 | FAILED |
| 2 | the extraction finished with errors (post steps not run) |
| 130 | stopped with Ctrl+C |

**Banners and the popup.** At the end the terminal prints a big `####` box saying DATASET BUILD FINISHED OK, FINISHED WITH ERRORS, FAILED or STOPPED. On FAILED or FINISHED WITH ERRORS, a **Windows message box also pops up**, so you notice even if the terminal is hidden.

### 7.5 What to do for each problem

| message (on screen / in log) | cause | fix |
|---|---|---|
| `archive folder not found … is the USB drive plugged in?` or `archive drive not found (unplugged?)` | the external drive is missing or has a different letter | plug it in, check it is `D:`, rerun |
| `only X GB free on C:\` / `disk almost full` / `No space left on device` | C: (or the output drive) is full. The run stops when below 0.5 GB and won't start below 1 GB. | free several GB on C: (empty the Recycle Bin, clear temp files, let Google Drive finish syncing or free up its cache), then rerun |
| `too many consecutive errors (20 in a row)` | something systematic (drive, disk, broken install) | read `run_errors.txt` for the first error, fix it, rerun |
| `WORKER PROCESS DIED` | usually out of memory | close other programs. If it repeats, use `--workers 1`. |
| `TIMEOUT` | one image took > 10 min (e.g. the laptop was asleep) | rerun. It will be retried. |
| `static table missing` / `frozen graph files missing` | a file in `output2\graph\` was deleted or moved | restore it (see 7.7), don't rebuild the graph |
| `... is incomplete and there is no copy in ...output ...` | the prepare step found a missing input folder | restore `output2\graph\`, `output2\external\openaq\` or `output2\external\weather\raw\` from a backup |
| `<script> failed (exit N)` | a post step failed | read `output2\post_logs\<script>.txt`, fix, then `python phase1\build_all.py --post-only` |
| `self-check failed` | check (a) or (b) found a difference | read `output2\check_report.txt` and `check_per_image.csv` (the `problem` column), and send them |

**Asking for help? Send these things:**

1. `phase1\output2\build_STATUS.txt` and `phase1\output2\traffic\run_STATUS.txt`
2. the **last 100 lines** of both logs (in PowerShell: `Get-Content phase1\output2\traffic\run_log.txt -Tail 100` and `Get-Content phase1\output2\build_log.txt -Tail 100`)
3. `phase1\output2\traffic\run_errors.txt` (if it exists), and the file in `phase1\output2\post_logs\` of a post step that failed (and `check_report.txt` if the check failed)
4. a **screenshot** of the terminal window (and of the popup, if one appeared)

### 7.6 Checking a result

```
python phase1\qa_extract.py day                               # sanity statistics over a processed day
python phase1\qa_extract.py crops 2025-06-11_19-52-20.png     # side-by-side crops of a screenshot
```

Note: `qa_extract.py` writes its PNGs to `phase1\output\qa\` (an old default path; it creates the folder if needed). It changes nothing in `output2`.

### 7.7 Rebuilding the graph or the static tables (normally: don't)

> **The graph is frozen. Don't rebuild it unless you know why.** Every traffic file refers to `seg_id`s. If the graph changes, all existing traffic files become meaningless and the whole archive must be processed again.

- **Rebuild the graph:** `python phase1\build_graph.py`. It reads `prototype\osm_check\graph_all_2025-06-11_a4d967.graphml`, `prototype\osm_check\scores.json` and 6 reference images in `sample_dataset\2025-06-11\`. It checks that its rebuilt main-road graph is identical to `graph_directed_2025-06-11_main.graphml.gz` from our first prototype. **Careful:** it writes into `phase1\output\graph\` (an old default path), not into `output2`, so you would then copy the result into `output2\graph\`.
- **Rebuild the static line tables:** `python phase1\extract_traffic.py --static`. This rewrites `lines_static.parquet`, `edges_static.parquet` and `segments_static.parquet`, again in `phase1\output\graph\`. It is needed after a graph rebuild, and again means re-extracting everything.
- **Restoring a lost graph file:** copy it back from a backup of `output2\graph\` (or from the archived earlier copy). Don't rebuild.

### 7.8 Rebuilding the clean index, weather and PM2.5 zone tables

These read the finished traffic, graph and OpenAQ files and never change them. The easiest way is `python phase1\build_all.py --post-only`. To run them one by one, use this order, from the project root, **always with `--root phase1\output2`** (without it they use the old default `phase1\output`):

```
python phase1\build_clean_index.py --root phase1\output2             # output2\clean\                (~5 min, reads all 113 days one at a time)
python phase1\build_weather.py --root phase1\output2 --offline       # output2\external\weather\     (from raw\; without --offline it makes ~40 small requests to Open-Meteo)
python phase1\build_pm25_zones.py --root phase1\output2              # output2\external\pm25_zones\  (~1 min; needs the two above)
```

---

## 8. Known limits and caveats

**In short:** the dataset covers only the roads Google draws; colours are Google's map states, not speeds; unknown is never free; there are blank screenshots, missing days and irregular gaps; PM2.5 and weather are limited; and patterns are associations, not causes.

**About the roads**

1. **Google draws only some roads.** We kept only road pieces where Google draws a traffic line on at least 50% of the length (`MIN_COVERAGE`). Of the 12,426 directed main-road pieces in OSM, 8,048 were kept. Quiet tertiary roads are the most often dropped. The dataset is **not** every road in Lahore.
2. **Two-way roads drawn as one line.** For 916 segments (`direction_observed = False`) Google draws one line for both directions. Both directions then get **the same reading**, and you can't tell which direction is jammed. Treat them with care in direction-sensitive analyses.
3. **Direction-side assignment is ~95% confident.** Where Google draws two lines, we assume the left-hand line belongs to the direction of travel, because Pakistan drives on the left. The checks (colour continuity where divided roads begin or end, and the shape of queues) agree with this. Our first prototype used the right-hand line, and we changed it.
4. **Segments outside the image.** 8 segments are completely outside the screenshot (`frac_in_image = 0`: Mohlanwal Road 348, 2563 and an unnamed road 3808–3810, 3945–3947). 8 more are partly outside (0.16–0.94, see section 4.5). The 8 fully outside, and the two partly-off ones that are never seen (349, 2562), are in `always_mask`.
5. **Rarely observed segments.** Over all 9,429 usable screenshots, 7 segments that lie fully inside the image are seen (≥ 50%) in under 2% of them: 56 and 2594 (unnamed tertiary), 3051 and 3516 (ندیم شہید روڈ, Nadeem Shaheed Road) never; 2151 and 3458 (Major Mustafa Sabir Shaheed Road) and 3266 (Workshop Road) 7–16 times. With 349 and 2562 and the 8 off-image ones, that makes the **17 segments with `always_mask = True`** (section 4.12). Seg 1102 (Model Town Road, 9 m) ended at 3.0% and is not masked.
6. **Very short segments.** 462 segments are under 100 m (min 5.2 m), mostly slip roads and junction stubs that couldn't be merged into a neighbour. A single pixel of colour can swing their fractions a lot.
7. **OSM attributes are incomplete.** `lanes` is missing for 84% of segments and `maxspeed` for 86%. OSM is volunteer-made: names can be Urdu, English or both, and tags can be inconsistent.

**About the traffic readings**

8. **Colours are Google's map states, not speeds.** They are a relative "how bad compared with normal", as decided by Google. Don't convert them into km/h.
9. **Failed tiles mean unknown, not free.** Always look at `frac_observed`. 902 of the 9,476 screenshots lose more than 20% of the image this way (`is_heavy_failed`), usually about 27%. It happens at every hour of the day (7–13% of screenshots in each hour), so it won't simply average out by time of day. Use the per-cell mask (`frac_observed ≥ 0.5`) rather than dropping these screenshots.
10. **Blank screenshots.** 47 screenshots are blank: 16 almost entirely failed tiles, and 31 white or unloaded screens (`failed_tile_frac = 0`, but no traffic line anywhere). All 47 have `frac_observed = 0` on every segment. One more, 2025-08-26 13:53:20 (89% failed tiles, 855 segments seen), is below the threshold of 1,000 but is kept as `blank_uncertain`. All are flagged in `clean/screenshot_flags.parquet` (`usable = False` for the 47). No file failed to open: the build had 0 errors.
11. **Irregular sampling.** The usual gap is about 16 minutes, but the first images of 2025-06-11 are 2–4 minutes apart, and there are archive gaps of 100 minutes (2025-07-15 18:14 → 19:53), 23.5 hours (2025-09-10 17:14 → 2025-09-11 16:44) and 18.3 hours (2025-09-25 18:39 → 2025-09-26 12:59), besides the missing days below (full list in section 4.9). Use the real timestamps. Resample to a fixed grid (e.g. 15 or 30 minutes) only on purpose and with a clear rule.
12. **Minor roads often go unobserved at night.** Between 00:00 and 05:59, Google often draws no traffic line on quieter roads, so they show as unknown. This is worst on **2025-06-12 to 2025-06-26**: tertiary roads then average only 0.51–0.66 observed at night (secondary 0.67–0.82), against about 0.85–0.94 from July onwards. Motorways and trunk roads stay at about 0.85–0.98. A night-time hole on a minor road means "not drawn", **not** "free": keep using the mask.
13. **Missing days.** No screenshots at all for 2025-07-10, 2025-08-02 to 2025-08-12, and 2025-08-17. Very short days: 2025-07-09 (8 images), 2025-07-11 (15), 2025-08-01 (17). Don't let a model read a missing day as "no traffic".
14. **Time zone is an assumption.** File names carry no time zone. We assume Lahore local time (UTC+5), which fits the daily rush-hour pattern (quietest about 04:00, busiest about 19:00).
15. **No filling of missing values.** Nowhere in the dataset are missing values filled in: unknown road stays unknown (`frac_observed < 1`, `level = 0`), missing PM2.5 hours stay NaN, and missing boundary-layer heights stay NaN. If you fill anything for a model, do it yourself, on purpose, and say how.

**About interpretation (rules for the report)**

16. **Pollution is an association, not causation.** A link between congestion and PM2.5 doesn't show that traffic caused the pollution. Weather, season, burning and dust all matter. In the same way, **successive congestion on neighbouring roads is not proof of propagation**: if road A turns red and then the connected road B turns red 16 minutes later, that is a pattern in the data. It does not prove the jam physically travelled from A to B, because both may share a common cause such as rush hour or an event.
17. **Don't broadcast area-level pollution onto every road** (see 4.15). One sensor value is not a per-road measurement. Traffic is averaged up to the sensor zone; pollution is never copied down to roads.

**About the PM2.5 data**

18. **Low-cost sensors overread in humid air.** Optical sensors count water-swollen particles as dust, so readings are too high during the monsoon (July–September). The devices' own humidity is included so that a correction can be applied later. Until then, use the data for **comparisons between zones and times, not for absolute levels**.
19. **Only 7 usable sensors**, with gaps in multi-day blocks. Require a minimum number of hours before computing a daily or zone mean. Two pairs of sensors are close together (Gulberg III & Forman Christian College 1.5 km, the two DHA-side sensors 1.1 km), so their zones overlap and they are not independent.
20. **Only PM2.5 is available.** No PM10 or NO2 exists for these sites in the window, and there is no reference-grade monitor (the US Consulate monitor stopped on 2025-03-04).

**About the weather data**

21. **Weather is model output.** The Open-Meteo values are ECMWF IFS forecasts on a ~9 km grid, not measurements, so one cell covers many neighbourhoods. `boundary_layer_height` is missing for 2025-09-18 05:00 to 2025-10-08 16:00. The rain has not yet been checked against the airport (section 6).

---

## 9. Credits and licences

| data | source | licence / terms | how to credit |
|---|---|---|---|
| Road network | **OpenStreetMap** contributors, via `osmnx` | **ODbL** (Open Database License) | "Road data © OpenStreetMap contributors, ODbL (openstreetmap.org/copyright)" |
| PM2.5 (AirGradient sensors, 21 sites) | **The Urban Unit / AirGradient**, via **OpenAQ** | **CC BY 4.0** (attribution required) | "PM2.5 data: The Urban Unit / AirGradient, via OpenAQ (openaq.org), CC BY 4.0" |
| PM2.5 (Clarity sensor 1894641) | **Clarity**, via OpenAQ | **CC0 1.0** (public domain) | credit appreciated, not required |
| Traffic screenshots | **Google Maps** traffic layer. The screenshot archive was provided by our course TA, **Aleem Shakeel**. | © Google. Collected for **non-commercial academic research only**. Don't redistribute the raw screenshots publicly. | "Traffic layer: Google Maps. Screenshots provided by Aleem Shakeel (course TA)." |
| Weather | **Open-Meteo** Historical Forecast API, model ECMWF IFS (data from ECMWF) | **CC BY 4.0** (attribution required) | "Weather data by Open-Meteo.com" (open-meteo.com/en/license) |
| Code | our team (Muhammad Tayyab Tahir Qureshi, Rifa Salman, Muhammad Ahmad): `prototype/` is our first prototype, `phase1/` is the pipeline | – | – |

OpenAQ also asks users to follow the terms of the original data providers: https://docs.openaq.org/about/about
