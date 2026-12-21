# Lahore Urban Traffic Dataset: the short guide

*Team: Muhammad Tayyab Tahir Qureshi, Rifa Salman, Muhammad Ahmad. Last updated 2026-12-19.*
*The dataset is `phase1/output2/` (built 2026-12-09: 9,476 screenshots, 0 errors, all checks passed). Column names below match the real files.*

This guide is enough to understand the dataset and start modelling (about 20 minutes). Every detail it leaves out (all example rows, exception lists, helper files, full build and troubleshooting steps, credits) is in **[DATASET_REFERENCE.md](DATASET_REFERENCE.md)**.

**Contents:** [1 In one minute](#1-the-dataset-in-one-minute) · [2 Words](#2-the-words-you-need) · [3 Folders](#3-folders) · [4 Tables](#4-the-tables) · [5 How they link](#5-how-the-tables-link) · [6 Rules](#6-the-rules) · [7 FAQ](#7-common-questions-faq) · [8 Loading](#8-loading-example) · [9 Rebuilding](#9-how-to-rebuild)

---

## 1. The dataset in one minute

- **Source:** Google Maps screenshots of Lahore with the traffic layer on, provided by our course TA, Aleem Shakeel. One every ~16 min, 2025-06-11 to 2025-10-14: 113 days, **9,476 screenshots**.
- **Roads (the graph):** Lahore's main roads (from OpenStreetMap) cut into **4,577 segments** (one per direction of travel), linked by **8,031 connections**. The graph is fixed: the same for every screenshot.
- **Traffic:** for every screenshot × segment, the share of the road that was green, orange, red or dark red, and how much we could see at all: **43,371,652 rows**.
- **Runs:** the same reading, but with positions: "dark red from 61 m to 90 m": **117,500,358 rows**.
- **Extra:** hourly weather (32 grid cells), hourly PM2.5 from 22 sensors (7 usable), and a table that puts each sensor's PM2.5 next to nearby traffic.
- **Time:** all times are Lahore local time (UTC+5).

---

## 2. The words you need

- **Segment** = one piece of main road (median 446 m) in **one direction**. A two-way road gives two segments. Each has an id `seg_id` (0–4576). Segments are the **nodes** of the graph.
- **Edge** = "a car can drive from segment A straight into segment B". Edges have a direction; U-turns are never edges.
- **Adjacency matrix** `A` (4,577 × 4,577): `A[i][j] = 1` if there is an edge i → j. Stored as a list of edges (`adjacency.parquet`) and as `edge_index.npy` (2 × 8,031, PyTorch Geometric format).

```
   seg 2211 ──▶ seg 0 ──▶ seg 1          seg 0 = Wellington Mall going east
                  │                      seg 1130 = the same road going west (a separate node)
                  └──▶ seg 2922          edges: 2211→0, 0→1, 0→2922   (no 0→1130: that is a U-turn)
```

- **Observed / unknown:** *observed* = we really saw a Google traffic line on that stretch. Everything else is **unknown** (no line drawn, map tile failed to load, or off the picture). Unknown is **never** "free".
- **Colour levels:** 0 = unknown, 1 = green (free), 2 = orange (moderate), 3 = red (heavy), 4 = dark red (severe). These are Google's map states, not speeds.
- **Shares (`frac_*`):** a share of the segment's **full length**, 0–1. Green is not stored: `free = frac_observed − frac_moderate − frac_heavy − frac_severe`.
- **Run** = one stretch of one segment, at one time, in one colour, with start and end in metres from the segment's start.
- **Mask** = a True/False flag that says which values to use. A cell (segment, time) counts as seen if `frac_observed ≥ 0.5`.
- **Parquet** = a compressed table file. Read with `pd.read_parquet(path)`.

```
  one segment, 500 m, one screenshot:
  |=====green=====|==orange==|..........unknown..........|
  0 m           150 m      250 m                        500 m
  frac_observed = 0.50   frac_moderate = 0.20   free = 0.30   unknown = 0.50
```

---

## 3. Folders

```
phase1/output2/                       THE DATASET
├── graph/          FIXED    segments.parquet, adjacency.parquet, edge_index.npy, segment_parts.parquet,
│                            segments_static.parquet (+ internal helpers: see the reference)
├── traffic/        CHANGES  traffic_<day>.parquet (113 files, USE THESE), timestamps.parquet,
│                            <day>/ folders with one small file per screenshot, run_STATUS.txt, run_log.txt
├── traffic_runs/   CHANGES  runs_<day>.parquet (113 files, USE THESE), <day>/ folders, README.md
├── clean/          FLAGS    screenshot_flags.parquet, segment_flags.parquet
├── external/
│   ├── weather/    HOURLY   weather_hourly.parquet, segment_to_weather_cell.parquet, weather_cells.csv
│   ├── openaq/     HOURLY   pm25_hourly.parquet, locations.csv, health_report.md
│   └── pm25_zones/ HOURLY   segment_to_sensor.parquet, zone_hourly.parquet
├── _reference/, post_logs/          used by the build's self-check
└── build_STATUS.txt (FINISHED_OK), build_log.txt, check_report.txt, check_per_image.csv
```

The screenshots themselves are on the external drive (`D:\Lahore\Images\PNG\<day>\`), not in the project.

---

## 4. The tables

Types: int = whole number, float = decimal, text, bool = True/False, time = date-time with time zone.

### graph/segments.parquet: the roads (graph nodes)
**One row = one segment.** 4,577 rows. Example: `seg 1 | Wellington Mall;Tufail Road | secondary | oneway False | 208.7 m`.

| column | meaning (units) |
|---|---|
| seg_id | segment id 0–4576, the key everywhere |
| name | road name(s) from OSM, several joined by `;`; None for 1,352 |
| road_type | road class: `motorway` (465, fast access-controlled), `trunk` (256, national highways), `primary` (819, main city roads), `secondary` (1,726, connecting roads), `tertiary` (1,311, smaller through roads) |
| highway | raw OSM tag(s), 65 combinations, e.g. `primary`, `primary_link` (= slip road), `secondary;tertiary` (mixed pieces) |
| oneway | True (2,940) = one-way road or one side of a divided road; False (1,637) = two-way, has a twin segment for the other direction |
| lanes, maxspeed (km/h), ref (road number, e.g. `L-20`, `N-5`, `M-2`) | text from OSM, mostly missing (84%, 86%, 90%); may be lists like `4;3` |
| bridge / tunnel | True = some part is on a bridge/flyover (579) / in a tunnel/underpass (113) |
| length_m | length along the road (metres) |
| n_parts | number of OSM pieces in the segment (1–10) |
| google_coverage | share of the length where Google draws a line (0.5–1) |
| mid_lon, mid_lat | midpoint (degrees) |
| geometry_wkt | the road shape as text `LINESTRING (lon lat, …)`, from start to end |
| start_node, end_node, osmid | OSM ids, for tracing back to OpenStreetMap |

### graph/adjacency.parquet and edge_index.npy: the connections (graph edges)
**One row = one edge.** 8,031 rows. Example: `src 0 | dst 1 | via_node 5286676780 | dist_m 372.2`.

| column | meaning (units) |
|---|---|
| src, dst | `seg_id` you come from / drive into |
| via_node | OSM id of the junction |
| dist_m | (length of src + length of dst) / 2, a possible edge weight (metres) |

`edge_index.npy` = the same edges as a (2, 8031) array, same order: row 0 = src, row 1 = dst.

### graph/segment_parts.parquet: map plumbing (no traffic)
**One row = one OSM road piece inside a segment.** 8,878 rows. Columns: `seg_id`, `part` (order in driving direction, 0 = first), `u`, `v`, `key` (the OSM piece), `frac_from`, `frac_to` (which part of the piece is used, 0–1), `length_m` (metres). Only the extraction uses it.

### graph/segments_static.parquet: can we trust this segment's reading?
**One row = one segment.** 4,577 rows.

| column | meaning |
|---|---|
| direction_share | share of the length where Google draws a separate line for this direction (0–1) |
| direction_observed | True (3,661) = the reading is for this direction alone; False (916) = Google draws one line for both directions, so this segment and its twin get the **same** reading |
| frac_in_image | share of the segment inside the screenshot (0–1); 1 for all but 16 segments, 0 for 8 |

### traffic/traffic_&lt;day&gt;.parquet: the traffic shares (main data)
**One row = one segment at one screenshot.** 4,577 rows per screenshot; 43,371,652 in total. Example: `2025-06-11 14:11:15+05:00 | seg 1 | 1.00 | 0.101 | 0.146 | 0.201` → 55% green.

| column | meaning (units) |
|---|---|
| timestamp | screenshot time (time, Asia/Karachi) |
| seg_id | segment id |
| frac_observed | share of the length really seen (0–1) |
| frac_moderate / frac_heavy / frac_severe | share of the full length drawn orange / red / dark red (0–1) |

Always `frac_moderate + frac_heavy + frac_severe ≤ frac_observed ≤ 1`.

### traffic/timestamps.parquet: the screenshots
**One row = one screenshot.** 9,476 rows. Columns: `file` (PNG name), `timestamp`, `failed_tile_frac` (share of the image lost to grey map tiles that failed to load, 0–1), `n_segments_observed` (segments with `frac_observed ≥ 0.5`), `seconds` (processing time). The gap is usually ~16 min but **not regular**: always use the real timestamps.

### traffic_runs/runs_&lt;day&gt;.parquet: where along each road each colour was
**One row = one run.** 117,500,358 rows (~2.7 runs per segment per screenshot). The runs of one segment at one time cover it from 0 m to its end, with no gaps.

| column | meaning (units) |
|---|---|
| timestamp, seg_id | as in the traffic table |
| run | order along the segment, 0 = first after the start (start = where traffic enters) |
| from_m, to_m | start and end of the stretch, from the segment's start (metres; accurate to ~±4 m) |
| from_frac, to_frac | the same as a share of the segment length (0–1) |
| level | 0 unknown, 1 green, 2 orange, 3 red, 4 dark red |

### clean/screenshot_flags.parquet: which screenshots to drop
**One row = one screenshot.** 9,476 rows.

| column | meaning |
|---|---|
| timestamp, timestamp_utc, file | which screenshot |
| failed_tile_frac, n_segments_observed | copied from timestamps.parquet |
| mean_frac_observed | mean `frac_observed` over all segments (0–1) |
| is_blank | True (48) = fewer than 1,000 segments seen |
| blank_uncertain | True (1) = blank by that rule but still shows real traffic; kept usable |
| blank_type | `ok` (9,428), `white_or_unloaded` (31, map never loaded), `failed_tiles` (16, whole image grey), `uncertain` (1) |
| is_heavy_failed | True (902) = more than 20% of the image lost to failed tiles. Information only: don't drop on it |
| **usable** | **True (9,429) / False (47). Use this to drop screenshots.** |

### clean/segment_flags.parquet: which segments to drop
**One row = one segment.** 4,577 rows. Columns: `frac_in_image` (0–1), `n_usable_seen` (usable screenshots where it was seen), `observed_rate` (that count / 9,429), **`always_mask`** (True for 17 = always leave out), `mask_reason`: `none` (4,560), `never_in_image` (8, fully off the picture), `never_seen` (6), `rarely_seen` (3, seen in under 2% of screenshots).

### external/weather/weather_hourly.parquet + segment_to_weather_cell.parquet
**Weather: one row = one grid cell (about 8 × 10 km) in one hour.** 32 cells × 3,024 hours = 96,768 rows. Model values (Open-Meteo, ECMWF IFS), not measurements. Columns: `cell_id`, `timestamp` (start of the hour), `timestamp_utc`, `temperature_2m_degC` (°C), `relative_humidity_2m_pct` (%), `precipitation_mm` and `rain_mm` (mm in the preceding hour), `wind_speed_10m_kmh` (km/h), `wind_direction_10m_deg` (degrees the wind comes from), `cloud_cover_pct` (%), `surface_pressure_hPa` (hPa), `boundary_layer_height_m` (m; height of the mixed air layer, low = traps pollution; missing 2025-09-18 to 2025-10-08), `has_data` (always True), `has_boundary_layer_height` (True 81,024 / False 15,744).
**Link: one row = one segment.** 4,577 rows: `seg_id`, `cell_id` (its nearest cell), `distance_km`.

### external/openaq/pm25_hourly.parquet: air pollution
**One row = one sensor in one hour.** 22 sensors × 3,024 hours = 66,528 rows. Columns: `location_id` (the sensor site), `sensor_id` (the PM2.5 channel id, not the same as `sensor_id` below), `timestamp` (start of the hour), `timestamp_utc`, `has_data` (True 43,021 / False 23,507 = outage), `pm25` (µg/m³), `n_readings`, `relativehumidity` (%), `temperature` (°C), `pm25_units`, `relativehumidity_units`, `temperature_units` (unit labels). Only 7 sensors are usable (`health_report.md`). Site details: `locations.csv`.

### external/pm25_zones/segment_to_sensor.parquet + zone_hourly.parquet
**Link: one row = one segment near one usable sensor.** 2,069 rows: `sensor_id` (= OpenAQ `location_id`), `seg_id`, `distance_km`, `radius_km` (1.5 or 2.5; a segment within 1.5 km is in both bands, so filter on one), `always_mask`.
**Zone table: one row = one sensor in one hour.** 7 × 3,024 = 21,168 rows. It holds the sensor's PM2.5 (`pm25_ugm3`, `has_pm25`, `pm25_n_readings`, `sensor_relativehumidity_pct`, `sensor_temperature_degC`), a summary of the traffic on its roads within 1.5 km (`n_screenshots`, `n_segments_in_zone`, `n_cells`, `n_cells_observed`, `mean_frac_observed`, `congestion_score` = 0 all green … 1 all dark red, `congested_length_share` = share of seen length red or dark red, `has_traffic`, `traffic_flag`: `ok` 17,912 / `no_usable_screenshot` 3,227 / `no_observed_segment` 29), and the weather of its nearest cell (`weather_cell_id`, `weather_cell_distance_km`, the weather columns above, `weather_has_data`). Missing traffic is NaN, never 0.

---

## 5. How the tables link

Two keys: **`seg_id`** (which road) and **`timestamp`** (when). Weather and PM2.5 are hourly: round the screenshot time down first (`timestamp.dt.floor("h")`).

```
              FIXED                                         CHANGES OVER TIME
 segments ─┬─ segments_static, segment_flags   ──seg_id──▶ traffic_<day>  (timestamp, seg_id)
 (seg_id)  ├─ segment_parts                                    │  timestamp
           ├─ adjacency / edge_index (src,dst)                 ├──▶ timestamps, screenshot_flags
           │                                                   │  (timestamp, seg_id)
           │                                                   └──▶ runs_<day>   (1 row : 1+ runs)
           ├─ segment_to_weather_cell ──cell_id──▶ weather_hourly (cell_id, hour)
           └─ segment_to_sensor ──sensor_id──▶ zone_hourly (sensor_id, hour)
                                   (= location_id) ──▶ pm25_hourly (location_id, hour)
```

`seg_id` is also the node number in `A` and `edge_index` (ids run 0–4576 with no gaps).

---

## 6. The rules

1. **Drop screenshots with `usable = False`** (47) — `clean/screenshot_flags.parquet`.
2. **Drop segments with `always_mask = True`** (17) — `clean/segment_flags.parquet`.
3. **A cell counts as seen only if `frac_observed ≥ 0.5`.** Use this as the loss mask.
4. **Never fill missing values.** Unknown road is unknown, not free. Missing PM2.5 and weather stay NaN. Nothing in the dataset is filled in; if you fill, do it on purpose and say how.
5. **Colours are Google's map states, not speeds.** Don't convert them to km/h.
6. **Pollution is never broadcast down to roads.** Traffic is averaged up to a sensor zone; one sensor value is not a per-road measurement.
7. **Association, not causation.** Congestion next to PM2.5, or red spreading to a neighbouring road, is a pattern, not proof of cause.

Other limits to know (details in the reference, section 8): only roads Google draws are included; 916 two-way segments share one reading; there are missing days (2025-07-10, 2025-08-02 to 08-12, 2025-08-17) and gaps; minor roads are often unseen at night; PM2.5 sensors overread in humid air.

---

## 7. Common questions (FAQ)

**Why do we need segments.parquet if we have the adjacency matrix?**
The adjacency matrix only says which ID connects to which ID. `segments.parquet` says what each ID *is*: its **length** (to turn shares into metres), its **road type** (a model feature), its **location** (to match weather cells and PM2.5 sensors, and to draw maps) and its **name** (to read the results).

**Does segment_parts show how much traffic each part has?**
No. It is fixed map plumbing: which OSM pieces make up a segment, in order. Only the extraction uses it. Traffic by position along the road is in `traffic_runs/`.

**What goes in the adjacency matrix and what goes in the node features?**
The adjacency matrix is the fixed connectivity (optionally weighted by `dist_m` or length). The traffic shares (and anything built from the runs) are **node features** that change every time step: an array of time × 4,577 × features.

**Where is "severe from this point to that point"?**
In `traffic_runs/runs_<day>.parquet`. Segment 2 (Katchery Road, 216.76 m) at 2025-06-11 14:11:15:

```
  |======= green =======|## dark red ##|=========== green ===========|
  0 m                61.35 m        89.98 m                     216.76 m
  run 0, level 1        run 1, level 4        run 2, level 1
```

The traffic table only says `frac_severe = 0.132` (28.6 m of 216.76 m).

---

## 8. Loading example

```python
import numpy as np, pandas as pd
R = r"G:\My Drive\MS AI\Semester_3\DLforTimeSpaceGraph\project\project\phase1\output2"
roads = pd.read_parquet(rf"{R}\graph\segments.parquet")              # 4,577 nodes
edge_index = np.load(rf"{R}\graph\edge_index.npy")                   # (2, 8031) edges
day = pd.read_parquet(rf"{R}\traffic\traffic_2025-06-11.parquet")
ok = pd.read_parquet(rf"{R}\clean\screenshot_flags.parquet").query("usable").timestamp
day = day[day.timestamp.isin(ok)].sort_values(["timestamp", "seg_id"])
day["frac_free"] = day.frac_observed - day.frac_moderate - day.frac_heavy - day.frac_severe
feats = ["frac_observed", "frac_free", "frac_moderate", "frac_heavy", "frac_severe"]
t, times = pd.factorize(day.timestamp)                                 # real times, not evenly spaced
X = np.full((len(times), len(roads), len(feats)), np.nan, np.float32)
X[t, day.seg_id.values] = day[feats].values                            # X: time x segments x features
mask = X[..., 0] >= 0.5                                                # seen cells only
drop = pd.read_parquet(rf"{R}\clean\segment_flags.parquet").query("always_mask").seg_id.values
mask[:, drop] = False
print(X.shape, edge_index.shape, round(mask.mean(), 3))               # (42, 4577, 5) (2, 8031) ...
```

For several days, `pd.concat` the day files first. More examples (weather join, runs query) are in the reference, sections 4.13, 4.16 and 5.

---

## 9. How to rebuild

You only need this to rebuild or repair the data. Full instructions and troubleshooting: reference section 7.

```
cd "G:\My Drive\MS AI\Semester_3\DLforTimeSpaceGraph\project\project"
python phase1\build_all.py D:\Lahore\Images\PNG --workers 2     # everything (~8 h)
python phase1\build_all.py --post-only                          # only clean/weather/PM2.5 + check
python phase1\build_all.py --check-only                         # only the self-check
```

- **Resume:** run the same command again; finished screenshots are skipped. **Stop:** Ctrl+C.
- **Max 2 workers** on this laptop (7.7 GB RAM, ~1.3–1.6 GB per worker). Keep **6–8 GB free on C:**. Keep `sample_dataset\2025-06-11\` (the extractor reads 6 reference screenshots from it).
- **Status:** `output2\build_STATUS.txt` (FINISHED_OK / FINISHED_WITH_ERRORS / FAILED / STOPPED). Exit codes: 0 OK, 1 failed, 2 finished with errors, 130 Ctrl+C.
- **If it fails, send:** both STATUS files, the last 100 lines of `build_log.txt` and `traffic\run_log.txt`, `traffic\run_errors.txt` if present, and a screenshot of the terminal.
