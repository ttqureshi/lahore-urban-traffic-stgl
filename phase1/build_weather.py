"""Build the hourly weather tables for the Lahore traffic dataset (Phase 1).

Source: Open-Meteo Historical Forecast API (https://historical-forecast-api.open-meteo.com/v1/forecast),
model ``ecmwf_ifs`` (ECMWF IFS HRES, ~9 km native grid), hourly, 2025-06-11 .. 2025-10-14,
timezone Asia/Karachi. No API key needed. Licence CC BY 4.0, "Weather data by Open-Meteo.com".

Steps
  1. Discovery: query a regular grid of points over the screenshot bounding box
     (lon 74.15-74.55, lat 31.35-31.70, step 0.025 deg) for one day. Open-Meteo answers each
     point with the coordinates of the model grid cell it used. De-duplicating those
     coordinates gives the distinct ~9 km cells that cover the image.
  2. Full download: for every distinct cell, request the full period at the cell's own
     coordinates (small batches, short sleep between requests).
  3. Write
       output/external/weather/raw/*.json                 every raw API response, untouched
       output/external/weather/weather_cells.csv          cell_id, lat, lon, elevation, ...
       output/external/weather/weather_hourly.parquet     one row per (cell, local hour)
       output/external/weather/weather_units.csv          variable -> unit
       output/external/weather/segment_to_weather_cell.parquet  seg_id -> nearest cell centre

Nothing is filled or interpolated: a missing API value stays NaN and has_data says so.
Rerun:  python phase1/build_weather.py           (re-downloads; raw files are overwritten)
        python phase1/build_weather.py --offline (rebuild tables from raw/ only)
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output", "external", "weather")
RAW = os.path.join(OUT, "raw")
SEGMENTS = os.path.join(ROOT, "output", "graph", "segments.parquet")

URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
START, END = "2025-06-11", "2025-10-14"
TZ = "Asia/Karachi"
VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain", "wind_speed_10m",
        "wind_direction_10m", "cloud_cover", "surface_pressure", "boundary_layer_height"]
BBOX = dict(lon0=74.15, lon1=74.55, lat0=31.35, lat1=31.70)
STEP = 0.025
HEADERS = {"User-Agent": "academic-research-weather-client/1.0"}
SLEEP = 1.5


def get(params, tries=4):
    for k in range(tries):
        r = requests.get(URL, params=params, headers=HEADERS, timeout=120)
        if r.status_code == 200:
            return r.json()
        print("  HTTP", r.status_code, r.text[:200])
        time.sleep(10 * (k + 1))
    raise RuntimeError("Open-Meteo request failed")


def discover():
    lons = np.round(np.arange(BBOX["lon0"], BBOX["lon1"] + 1e-9, STEP), 4)
    lats = np.round(np.arange(BBOX["lat0"], BBOX["lat1"] + 1e-9, STEP), 4)
    pts = [(la, lo) for la in lats for lo in lons]
    print(f"discovery: {len(pts)} query points")
    rows = []
    for b in range(0, len(pts), 50):
        chunk = pts[b:b + 50]
        js = get(dict(latitude=",".join(str(p[0]) for p in chunk),
                      longitude=",".join(str(p[1]) for p in chunk),
                      hourly="temperature_2m", models=MODEL, start_date=START, end_date=START,
                      timezone=TZ))
        js = js if isinstance(js, list) else [js]
        with open(os.path.join(RAW, f"discovery_{b // 50:02d}.json"), "w", encoding="utf-8") as f:
            json.dump(dict(query_points=chunk, responses=js), f)
        for (qla, qlo), r in zip(chunk, js):
            rows.append(dict(q_lat=qla, q_lon=qlo, lat=r["latitude"], lon=r["longitude"]))
        time.sleep(SLEEP)
    d = pd.DataFrame(rows)
    cells = (d.groupby(["lat", "lon"]).size().rename("n_query_points").reset_index()
             .sort_values(["lat", "lon"], ascending=[False, True]).reset_index(drop=True))
    print(f"distinct cells: {len(cells)}")
    return cells


def download(cells):
    for b in range(0, len(cells), 4):
        chunk = cells.iloc[b:b + 4]
        js = get(dict(latitude=",".join(f"{v:.6f}" for v in chunk.lat),
                      longitude=",".join(f"{v:.6f}" for v in chunk.lon),
                      hourly=",".join(VARS), models=MODEL, start_date=START, end_date=END,
                      timezone=TZ))
        js = js if isinstance(js, list) else [js]
        for (_, c), r in zip(chunk.iterrows(), js):
            r["_request"] = dict(lat=c.lat, lon=c.lon, model=MODEL, url=URL)
            fn = os.path.join(RAW, f"cell_{c.lat:.6f}_{c.lon:.6f}.json")
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(r, f)
        print(f"  downloaded cells {b}..{b + len(chunk) - 1}")
        time.sleep(SLEEP)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def build_tables():
    files = sorted(glob.glob(os.path.join(RAW, "cell_*.json")))
    resp = [json.load(open(f, encoding="utf-8")) for f in files]
    disc = pd.read_csv(os.path.join(OUT, "_discovery_cells.csv"))
    cells = pd.DataFrame([dict(lat=r["_request"]["lat"], lon=r["_request"]["lon"],
                               grid_lat=r["latitude"], grid_lon=r["longitude"],
                               elevation_m=r["elevation"], _r=r) for r in resp])
    cells = cells.merge(disc, on=["lat", "lon"], how="left")
    cells = cells.sort_values(["lat", "lon"], ascending=[False, True]).reset_index(drop=True)
    cells.insert(0, "cell_id", np.arange(len(cells), dtype=np.int16))
    units = {}
    frames = []
    for _, c in cells.iterrows():
        h = c._r["hourly"]
        units.update({k: v for k, v in c._r["hourly_units"].items() if k != "time"})
        df = pd.DataFrame({v: pd.to_numeric(pd.Series(h.get(v, [None] * len(h["time"]))), errors="coerce")
                           for v in VARS})
        ts = pd.to_datetime(h["time"]).tz_localize(TZ)
        df.insert(0, "timestamp", ts)
        df.insert(1, "timestamp_utc", ts.tz_convert("UTC"))
        df.insert(0, "cell_id", c.cell_id)
        frames.append(df)
    w = pd.concat(frames, ignore_index=True)
    core = [v for v in VARS if v != "boundary_layer_height"]
    # has_data: all 8 core variables present. boundary_layer_height has its own flag because
    # Open-Meteo has a known hole in it (2025-09-18 05:00 .. 2025-10-08 16:00 local, all cells).
    w["has_data"] = w[core].notna().all(axis=1)
    w["has_boundary_layer_height"] = w["boundary_layer_height"].notna()
    rename = {v: f"{v}_{units[v]}".replace("°C", "degC").replace("%", "pct").replace("km/h", "kmh")
              .replace("°", "deg").replace("/", "") for v in VARS}
    w = w.rename(columns=rename)
    pd.DataFrame([dict(variable=v, column=rename[v], unit=units[v]) for v in VARS]).to_csv(
        os.path.join(OUT, "weather_units.csv"), index=False)
    w.to_parquet(os.path.join(OUT, "weather_hourly.parquet"), index=False)
    cells["centre_in_bbox"] = (cells.lat.between(BBOX["lat0"], BBOX["lat1"])
                               & cells.lon.between(BBOX["lon0"], BBOX["lon1"]))
    out_cells = cells[["cell_id", "lat", "lon", "elevation_m", "n_query_points", "centre_in_bbox"]].rename(
        columns={"elevation_m": "elevation"})
    out_cells.to_csv(os.path.join(OUT, "weather_cells.csv"), index=False)

    seg = pd.read_parquet(SEGMENTS, columns=["seg_id", "mid_lon", "mid_lat"])
    D = haversine_km(seg.mid_lat.values[:, None], seg.mid_lon.values[:, None],
                     cells.lat.values[None, :], cells.lon.values[None, :])
    k = D.argmin(axis=1)
    s2c = pd.DataFrame(dict(seg_id=seg.seg_id.values, cell_id=cells.cell_id.values[k].astype(np.int16),
                            distance_km=D[np.arange(len(seg)), k].round(3)))
    s2c.to_parquet(os.path.join(OUT, "segment_to_weather_cell.parquet"), index=False)
    print(f"cells {len(cells)}, hourly rows {len(w)}, has_data False {int((~w.has_data).sum())}, "
          f"no boundary_layer_height {int((~w.has_boundary_layer_height).sum())}")
    print("nulls per variable:", w.drop(columns=["cell_id", "timestamp", "timestamp_utc", "has_data",
                                                 "has_boundary_layer_height"])
          .isna().sum().to_dict())
    print("segments per cell:", s2c.cell_id.value_counts().sort_index().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="rebuild tables from raw/ only")
    ap.add_argument("--root", default=None, help="output folder to read/write (default phase1/output)")
    a = ap.parse_args()
    if a.root:
        global OUT, RAW, SEGMENTS
        OUT = os.path.join(os.path.abspath(a.root), "external", "weather")
        RAW = os.path.join(OUT, "raw")
        SEGMENTS = os.path.join(os.path.abspath(a.root), "graph", "segments.parquet")
    os.makedirs(RAW, exist_ok=True)
    if not a.offline:
        cells = discover()
        cells.to_csv(os.path.join(OUT, "_discovery_cells.csv"), index=False)
        download(cells)
    build_tables()


if __name__ == "__main__":
    main()
