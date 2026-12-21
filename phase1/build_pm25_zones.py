"""Build the PM2.5 <-> road link table and the sensor-zone hourly table (Phase 1).

Reads (never modifies):
    output/graph/segments.parquet                     mid_lon, mid_lat, length_m
    output/external/openaq/locations.csv, pm25_hourly.parquet
    output/clean/screenshot_flags.parquet, segment_flags.parquet   (run build_clean_index.py first)
    output/external/weather/weather_cells.csv, weather_hourly.parquet (run build_weather.py first)
    output/traffic/traffic_<day>.parquet              read one day at a time
Writes  output/external/pm25_zones/
    segment_to_sensor.parquet  (sensor_id, seg_id, distance_km, radius_km, always_mask)
        One row per (sensor, segment, radius) for radius 1.5 km and 2.5 km. A segment within
        1.5 km therefore appears twice (radius_km 1.5 and 2.5); filter on radius_km to choose.
        Overlapping zones keep one row per sensor.
    zone_hourly.parquet  one row per sensor per local hour, 2025-06-11 00:00 .. 2025-10-14 23:00
        Traffic is aggregated UP from the 1.5 km zone to the sensor-hour (never the other way):
        only usable screenshots, non-masked segments, and cells with frac_observed >= 0.5.
          congestion_score       = mean over valid (segment, screenshot) cells of
                                   (moderate + 2 heavy + 3 severe) / (3 observed)
          congested_length_share = sum((heavy + severe) * length_m) / sum(observed * length_m)
          mean_frac_observed     = mean frac_observed over all zone cells (incl. unobserved)
        Hours without usable screenshots, or without any valid cell, get NaN traffic and a flag.
        Nothing is filled.

The sensor_id used here is the OpenAQ location id (as in health_report.md).
Run:  python phase1/build_pm25_zones.py
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output", "external", "pm25_zones")
GRAPH = os.path.join(ROOT, "output", "graph")
TRAFFIC = os.path.join(ROOT, "output", "traffic")
CLEAN = os.path.join(ROOT, "output", "clean")
OPENAQ = os.path.join(ROOT, "output", "external", "openaq")
WEATHER = os.path.join(ROOT, "output", "external", "weather")


def set_root(out_root):
    """--root: read and write another output folder (e.g. phase1/output2). Default: phase1/output."""
    global OUT, GRAPH, TRAFFIC, CLEAN, OPENAQ, WEATHER
    j = lambda *p: os.path.join(out_root, *p)
    OUT, GRAPH, TRAFFIC = j("external", "pm25_zones"), j("graph"), j("traffic")
    CLEAN, OPENAQ, WEATHER = j("clean"), j("external", "openaq"), j("external", "weather")

SENSORS = [4618814, 4568423, 4566427, 4527173, 4527306, 4700982, 4757305]
RADII = [1.5, 2.5]
ZONE_R = 1.5
OBS = 0.5
TZ = "Asia/Karachi"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def main():
    os.makedirs(OUT, exist_ok=True)
    seg = pd.read_parquet(os.path.join(GRAPH, "segments.parquet"),
                          columns=["seg_id", "mid_lon", "mid_lat", "length_m"])
    segf = pd.read_parquet(os.path.join(CLEAN, "segment_flags.parquet"))
    loc = pd.read_csv(os.path.join(OPENAQ, "locations.csv"))
    loc = loc[loc.location_id.isin(SENSORS)].set_index("location_id").loc[SENSORS].reset_index()

    # ---------------- segment_to_sensor
    D = haversine_km(loc.lat.values[:, None], loc.lon.values[:, None],
                     seg.mid_lat.values[None, :], seg.mid_lon.values[None, :])
    rows = []
    for r in RADII:
        i, j = np.where(D <= r)
        rows.append(pd.DataFrame(dict(sensor_id=loc.location_id.values[i], seg_id=seg.seg_id.values[j],
                                      distance_km=D[i, j].round(4), radius_km=r)))
    s2s = pd.concat(rows, ignore_index=True)
    s2s = s2s.merge(segf[["seg_id", "always_mask"]], on="seg_id", how="left")
    s2s = s2s.sort_values(["radius_km", "sensor_id", "distance_km"]).reset_index(drop=True)
    s2s["sensor_id"] = s2s.sensor_id.astype("int64")
    s2s.to_parquet(os.path.join(OUT, "segment_to_sensor.parquet"), index=False)

    # report counts and overlaps
    for r in RADII:
        z = s2s[s2s.radius_km == r]
        cnt = z.groupby("sensor_id").agg(n=("seg_id", "size"), n_masked=("always_mask", "sum"))
        print(f"\nradius {r} km: segments per sensor\n{cnt.loc[SENSORS].to_string()}")
        multi = z.groupby("seg_id").sensor_id.nunique()
        print(f"segments in >1 zone: {int((multi > 1).sum())}")
        pairs = z[z.seg_id.isin(multi[multi > 1].index)].groupby("seg_id").sensor_id.apply(
            lambda s: tuple(sorted(s))).value_counts()
        print(pairs.to_string())
    print("sensor-to-sensor distances (km):")
    dd = haversine_km(loc.lat.values[:, None], loc.lon.values[:, None], loc.lat.values[None], loc.lon.values[None])
    print(pd.DataFrame(dd.round(2), index=loc.location_id, columns=loc.location_id).to_string())

    # ---------------- zone traffic, one day at a time
    zone = s2s[(s2s.radius_km == ZONE_R) & ~s2s.always_mask][["sensor_id", "seg_id"]]
    zone = zone.merge(seg[["seg_id", "length_m"]], on="seg_id")
    zone_segs = np.unique(zone.seg_id)
    shots = pd.read_parquet(os.path.join(CLEAN, "screenshot_flags.parquet"))
    usable = set(shots.timestamp[shots.usable])
    parts = []
    for f in sorted(glob.glob(os.path.join(TRAFFIC, "traffic_*.parquet"))):
        d = pd.read_parquet(f)
        d["timestamp"] = d["timestamp"].astype(f"datetime64[ns, {TZ}]")
        d = d[d.seg_id.isin(zone_segs) & d.timestamp.isin(usable)]
        d = d.merge(zone, on="seg_id")       # overlap: a segment counts once for each sensor
        d["hour"] = d.timestamp.dt.floor("h")
        v = d.frac_observed >= OBS
        d["valid"] = v
        d["score"] = np.where(v, (d.frac_moderate + 2 * d.frac_heavy + 3 * d.frac_severe)
                              / (3 * d.frac_observed.where(v)), np.nan)
        d["cong_len"] = np.where(v, (d.frac_heavy + d.frac_severe) * d.length_m, 0.0)
        d["obs_len"] = np.where(v, d.frac_observed * d.length_m, 0.0)
        g = d.groupby(["sensor_id", "hour"]).agg(
            n_cells=("seg_id", "size"), n_cells_valid=("valid", "sum"), score_sum=("score", "sum"),
            cong_len=("cong_len", "sum"), obs_len=("obs_len", "sum"), obs_sum=("frac_observed", "sum"))
        parts.append(g)
        print(os.path.basename(f), len(d))
    agg = pd.concat(parts).groupby(level=[0, 1]).sum()

    # ---------------- assemble the sensor-hour grid
    hours = pd.date_range("2025-06-11 00:00", "2025-10-14 23:00", freq="h", tz=TZ)
    grid = pd.MultiIndex.from_product([SENSORS, hours], names=["sensor_id", "hour"]).to_frame(index=False)
    z = grid.merge(agg.reset_index(), on=["sensor_id", "hour"], how="left")
    nshot = shots[shots.usable].groupby(shots.timestamp.dt.floor("h")).size()
    z["n_screenshots"] = z.hour.map(nshot).fillna(0).astype("int16")
    nzone = zone.groupby("sensor_id").size()
    z["n_segments_in_zone"] = z.sensor_id.map(nzone).astype("int16")
    for c in ["n_cells", "n_cells_valid"]:
        z[c] = z[c].fillna(0).astype("int32")
    has_valid = z.n_cells_valid > 0
    z["congestion_score"] = (z.score_sum / z.n_cells_valid).where(has_valid)
    z["congested_length_share"] = (z.cong_len / z.obs_len).where(has_valid & (z.obs_len > 0))
    z["mean_frac_observed"] = (z.obs_sum / z.n_cells).where(z.n_cells > 0)
    z["traffic_flag"] = np.select([z.n_screenshots == 0, ~has_valid],
                                  ["no_usable_screenshot", "no_observed_segment"], "ok")
    z["has_traffic"] = z.traffic_flag == "ok"
    z = z.rename(columns={"hour": "timestamp", "n_cells_valid": "n_cells_observed"})

    # PM2.5 from the sensor (location) itself
    pm = pd.read_parquet(os.path.join(OPENAQ, "pm25_hourly.parquet"))
    pm = pm[pm.location_id.isin(SENSORS)].drop(columns=["sensor_id"]).rename(columns={"location_id": "sensor_id", "has_data": "has_pm25",
                                                          "n_readings": "pm25_n_readings",
                                                          "relativehumidity": "sensor_relativehumidity_pct",
                                                          "temperature": "sensor_temperature_degC",
                                                          "pm25": "pm25_ugm3"})
    pm = pm[["sensor_id", "timestamp", "pm25_ugm3", "has_pm25", "pm25_n_readings",
             "sensor_relativehumidity_pct", "sensor_temperature_degC"]]
    z = z.merge(pm, on=["sensor_id", "timestamp"], how="left")
    z["has_pm25"] = z.has_pm25.fillna(False).astype(bool)

    # weather from the cell nearest the sensor
    cells = pd.read_csv(os.path.join(WEATHER, "weather_cells.csv"))
    Dw = haversine_km(loc.lat.values[:, None], loc.lon.values[:, None], cells.lat.values[None], cells.lon.values[None])
    k = Dw.argmin(axis=1)
    sens_cell = pd.DataFrame(dict(sensor_id=loc.location_id.values, weather_cell_id=cells.cell_id.values[k],
                                  weather_cell_distance_km=Dw[np.arange(len(loc)), k].round(3)))
    print("\nweather cell per sensor:\n", sens_cell.to_string())
    w = pd.read_parquet(os.path.join(WEATHER, "weather_hourly.parquet")).drop(columns=["timestamp_utc"])
    w = w.rename(columns={"cell_id": "weather_cell_id", "has_data": "weather_has_data"})
    z = z.merge(sens_cell, on="sensor_id").merge(w, on=["weather_cell_id", "timestamp"], how="left")

    z.insert(1, "sensor_name", z.sensor_id.map(loc.set_index("location_id").name).str.strip())
    z.insert(3, "timestamp_utc", z.timestamp.dt.tz_convert("UTC"))
    front = ["sensor_id", "sensor_name", "timestamp", "timestamp_utc", "pm25_ugm3", "has_pm25", "pm25_n_readings",
             "sensor_relativehumidity_pct", "sensor_temperature_degC", "n_screenshots", "n_segments_in_zone",
             "n_cells", "n_cells_observed", "mean_frac_observed", "congestion_score", "congested_length_share",
             "has_traffic", "traffic_flag", "weather_cell_id", "weather_cell_distance_km"]
    z = z[front + [c for c in z.columns if c not in front and c not in
                   ("score_sum", "cong_len", "obs_len", "obs_sum")]]
    z = z.sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
    z.to_parquet(os.path.join(OUT, "zone_hourly.parquet"), index=False)
    print("\nzone_hourly rows:", len(z))
    print(z.groupby("sensor_id").agg(hours=("timestamp", "size"), pm=("has_pm25", "sum"),
                                     traffic=("has_traffic", "sum"),
                                     both=("has_traffic", lambda s: int((s & z.loc[s.index, "has_pm25"]).sum())),
                                     score=("congestion_score", "mean")).to_string())
    print(z.traffic_flag.value_counts().to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="output folder to read/write (default phase1/output)")
    a = ap.parse_args()
    if a.root:
        set_root(os.path.abspath(a.root))
    main()
