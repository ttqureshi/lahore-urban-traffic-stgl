# OpenAQ PM2.5, Lahore, 2025-06-11 to 2025-10-14

Hourly PM2.5 from the low-cost sensors OpenAQ holds inside the study bbox (lon 74.15–74.55, lat 31.35–31.70), for the local days 2025-06-11 to 2025-10-14.

## Source
- Data: OpenAQ public archive on AWS, bucket `openaq-data-archive` (anonymous, no key).
  Path: `records/csv.gz/locationid=<id>/year=<YYYY>/month=<MM>/location-<id>-<YYYYMMDD>.csv.gz`.
  Docs: https://docs.openaq.org/aws/quick-start
- Location metadata: the server-rendered pages of the OpenAQ Explorer, `https://explore.openaq.org/locations/<id>` (no key).

## Licence and attribution
The licence is set per location in OpenAQ's metadata (see `locations.csv`):
- AirGradient sensors (owner The Urban Unit / AirGradient): **CC BY 4.0**. Attribution is required, e.g. "PM2.5 data: The Urban Unit / AirGradient, via OpenAQ (openaq.org), CC BY 4.0".
- Clarity sensor 1894641: **CC0 1.0**.

OpenAQ also asks users to follow third-party terms (https://docs.openaq.org/about/about).

## How the location list was found
The v3 API (`/locations?bbox=...`) and the Explorer map tiles both need an API key, so neither was used. Instead:
1. Candidate IDs (`candidate_ids.txt`) came from a public Lahore sensor inventory on GitHub (`amna-rkhan/Lahore-Smog-`, `Lahore_PM25_Sensor_Inventory.csv`).
2. Each ID was checked against OpenAQ's own Explorer page (`find_locations.py`).
3. Locations inside the bbox whose dates overlap the window were kept: 22 in total.

This list may be incomplete. Once a key exists, run:
`GET https://api.openaq.org/v3/locations?bbox=74.15,31.35,74.55,31.70&limit=1000` (header `X-API-Key`)
and compare its results with `locations.csv`.

## Outputs (`../../output/external/openaq/`)
- `raw/<id>/*.csv.gz`: archive files exactly as downloaded.
- `locations_meta.json`: the parsed Explorer metadata for every candidate.
- `locations.csv`: one row per location (id, name, lat, lon, provider, owner, licence, first and last date, parameters, hours in window, % missing).
- `pm25_hourly.parquet`: long format on a complete hourly grid, 22 locations × 3024 h. Columns:
  - `location_id`, `sensor_id`: the PM2.5 sensor.
  - `timestamp`: the **start** of the hour, Asia/Karachi. OpenAQ labels each hourly value by the end of its hour; the label is shifted back by one hour here.
  - `timestamp_utc`
  - `has_data`
  - `pm25` (µg/m³)
  - `n_readings`
  - `relativehumidity` (%) and `temperature` (c): the same device's own channels.
  - unit columns.

  Missing hours are rows with `has_data = False`. Nothing is filled, cleaned or humidity-corrected. The Clarity unit reports irregular readings every 20–30 min; these are averaged into their hour.
- `health_report.md`: a quality report for each sensor, with a verdict on which sensors are usable.

## Rerun
From this folder (`-E -P` keeps the script's own folder and the current directory off the import path while still finding pandas):
```
python -E -P find_locations.py   # refresh metadata (~110 page fetches)
python -E -P dl.py               # download missing archive files
python -E -P build_dataset.py    # locations.csv, pm25_hourly.parquet, health_report.md
```
Needs Python 3.11+, pandas and pyarrow.
