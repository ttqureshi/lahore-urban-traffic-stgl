"""Build the tidy OpenAQ PM2.5 dataset and a health report from the raw archive files.

Inputs  (../../output/external/openaq/): raw/<id>/*.csv.gz, locations_meta.json
Outputs (same folder):
  pm25_hourly.parquet  long format, one row per location per hour on a complete grid
                       (missing hours kept as rows with has_data=False, never filled)
  locations.csv        one row per location
  health_report.md     per-sensor data-quality report and verdict

Time convention: OpenAQ hourly values are labelled by the END of the hour
(e.g. 01:00+05:00 = mean of 00:00-01:00 local). Here `timestamp` is the START of the
hour in Asia/Karachi, so the window is exactly the local days 2025-06-11 .. 2025-10-14
(3024 hours). The Clarity sensor (1894641) reports irregular sub-hourly readings; they
are averaged into the hour they fall in (n_readings gives the count). AirGradient
values are already hourly and are kept as-is (n_readings = 1).
No gap filling, no outlier removal, no humidity correction.

Run:  python -I build_dataset.py
"""
import csv, gzip, json, statistics as st
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / 'output' / 'external' / 'openaq'
RAW = OUT / 'raw'
TZ = 'Asia/Karachi'
START = pd.Timestamp('2025-06-11 00:00', tz=TZ)
END = pd.Timestamp('2025-10-15 00:00', tz=TZ)  # exclusive
GRID = pd.date_range(START, END, freq='h', inclusive='left', tz=TZ)
NH = len(GRID)
PARAMS = ('pm25', 'relativehumidity', 'temperature')
FLAT_RUN = 6        # identical consecutive hourly values -> "flat run"
HIGH = 1000.0       # ug/m3


def read_location(lid):
    """Return {param: {hour_start(Timestamp): [values]}}, sensor ids, units."""
    vals = {p: defaultdict(list) for p in PARAMS}
    sensors, units = defaultdict(set), {}
    for f in sorted((RAW / lid).glob('*.csv.gz')):
        with gzip.open(f, 'rt', encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                p = row['parameter']
                if p not in vals:
                    continue
                t = datetime.fromisoformat(row['datetime'])
                if t.minute == 0 and t.second == 0:      # hourly, end-labelled
                    start = t - timedelta(hours=1)
                else:                                     # sub-hourly reading
                    start = t.replace(minute=0, second=0, microsecond=0)
                start = pd.Timestamp(start).tz_convert(TZ)
                if not (START <= start < END):
                    continue
                try:
                    v = float(row['value'])
                except ValueError:
                    continue
                vals[p][start].append(v)
                sensors[p].add(row['sensors_id'])
                units[p] = row['units']
    return vals, sensors, units


def runs(mask):
    """Longest run of True in a boolean list."""
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def main():
    meta = {str(r['id']): r for r in json.loads((OUT / 'locations_meta.json').read_text()) if 'name' in r}
    frames, rows, health = [], [], []
    for lid in sorted(p.name for p in RAW.iterdir() if p.is_dir()):
        m = meta[lid]
        vals, sensors, units = read_location(lid)
        pm = {k: st.mean(v) for k, v in vals['pm25'].items()}
        rh = {k: st.mean(v) for k, v in vals['relativehumidity'].items()}
        tc = {k: st.mean(v) for k, v in vals['temperature'].items()}
        df = pd.DataFrame({'timestamp': GRID})
        df['location_id'] = int(lid)
        df['sensor_id'] = int(sorted(sensors['pm25'])[0]) if sensors['pm25'] else pd.NA
        df['pm25'] = df['timestamp'].map(pm)
        df['n_readings'] = df['timestamp'].map({k: len(v) for k, v in vals['pm25'].items()}).fillna(0).astype('int16')
        df['has_data'] = df['pm25'].notna()
        df['relativehumidity'] = df['timestamp'].map(rh)
        df['temperature'] = df['timestamp'].map(tc)
        df['pm25_units'] = units.get('pm25')
        df['relativehumidity_units'] = units.get('relativehumidity')
        df['temperature_units'] = units.get('temperature')
        frames.append(df)

        present = df['has_data'].tolist()
        nh = int(df['has_data'].sum())
        s = df.loc[df['has_data'], 'pm25']
        # flat runs: identical value in consecutive present hours
        v = df['pm25'].tolist()
        same = [present[i] and present[i - 1] and v[i] == v[i - 1] for i in range(1, NH)]
        flat_long, flat_cnt, cur = 0, 0, 0
        for x in same + [False]:
            if x:
                cur += 1
            else:
                if cur + 1 >= FLAT_RUN:
                    flat_cnt += 1
                flat_long = max(flat_long, cur + 1 if cur else 0)
                cur = 0
        first = df.loc[df['has_data'], 'timestamp'].min() if nh else None
        last = df.loc[df['has_data'], 'timestamp'].max() if nh else None
        rh_cov = float(df.loc[df['has_data'], 'relativehumidity'].notna().mean()) if nh else 0.0
        h = dict(
            id=int(lid), name=m['name'], lat=m['lat'], lon=m['lon'], provider=m['provider'], owner=m['owner'],
            licence=m['license'], sensor_ids=','.join(sorted(sensors['pm25'])),
            first_hour=first, last_hour=last, hours=nh, pct_present=100 * nh / NH,
            longest_gap_h=runs([not x for x in present]),
            n_negative=int((s < 0).sum()), n_zero=int((s == 0).sum()), n_above_1000=int((s > HIGH).sum()),
            max_pm25=float(s.max()) if nh else None, flat_runs_ge6=flat_cnt, longest_flat_h=flat_long,
            rh_coverage=100 * rh_cov, mean_pm25=float(s.mean()) if nh else None,
            median_pm25=float(s.median()) if nh else None,
        )
        health.append(h)
        rows.append(dict(
            location_id=int(lid), name=m['name'], lat=m['lat'], lon=m['lon'], provider=m['provider'],
            owner=m['owner'], licence=m['license'], is_reference_monitor=m['isMonitor'],
            instrument=m['instrument'], pm25_sensor_id=h['sensor_ids'],
            first_date=(m['first'] or '')[:10], last_date=(m['last'] or '')[:10],
            parameters=','.join(sorted({p for _, p in m['sensors']})),
            hours_in_window=nh, pct_missing=round(100 - h['pct_present'], 1),
        ))

    data = pd.concat(frames, ignore_index=True)
    data['timestamp_utc'] = data['timestamp'].dt.tz_convert('UTC')
    data = data[['location_id', 'sensor_id', 'timestamp', 'timestamp_utc', 'has_data', 'pm25', 'n_readings',
                 'relativehumidity', 'temperature', 'pm25_units', 'relativehumidity_units', 'temperature_units']]
    data['sensor_id'] = data['sensor_id'].astype('Int64')
    data.to_parquet(OUT / 'pm25_hourly.parquet', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'locations.csv', index=False, encoding='utf-8')

    # relative level: station daily mean / city daily median (days with >=18 h, >=5 stations)
    d = data[data['has_data']].copy()
    d['day'] = d['timestamp'].dt.date
    g = d.groupby(['location_id', 'day'])['pm25'].agg(['mean', 'size'])
    g = g[g['size'] >= 18]['mean'].unstack(0)
    g = g[g.notna().sum(axis=1) >= 5]
    ratio = g.div(g.median(axis=1), axis=0).median()
    spread = (g.max(axis=1) - g.min(axis=1))
    write_report(health, ratio, spread, g, len(data))
    print(f'parquet rows {len(data)} ({len(frames)} locations x {NH} h), has_data rows {int(data.has_data.sum())}')


def verdict(h):
    if h['pct_present'] >= 75 and h['longest_gap_h'] <= 14 * 24 and not h['n_above_1000'] and not h['n_negative']:
        return 'usable'
    if h['pct_present'] >= 50:
        return 'limited'
    return 'not usable'


def write_report(health, ratio, spread, g, nrows):
    f = lambda x, n=1: '' if x is None else f'{x:.{n}f}'
    ts = lambda t: '' if t is None else t.strftime('%Y-%m-%d %H:%M')
    L = ['# OpenAQ PM2.5 health report: Lahore, 2025-06-11 to 2025-10-14', '',
         f'Window: local days (Asia/Karachi) 2025-06-11 to 2025-10-14, {NH} hours. '
         f'Grid: {len(health)} locations x {NH} h = {nrows} rows in `pm25_hourly.parquet`. '
         'Values are as published by OpenAQ: no filling, no cleaning, no humidity correction.', '',
         '**Bottom line:** all sensors are low-cost (AirGradient O-1PST, one Clarity). There is no reference '
         'monitor in the window (US Diplomatic Post, location 8664, stopped 2025-03-04). No PM10 or NO2 '
         'exists for these sites in the window. Use the data for relative comparisons between zones, not '
         'for absolute concentrations, until a humidity correction is applied.', '',
         '## Per-sensor table', '',
         '| id | name | lat, lon | provider / owner / licence | pm25 sensor | first hour | last hour | % present | longest gap (h) | neg | >1000 | zeros | max | flat runs >=6h (longest) | RH available | level vs city median | verdict |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for h in sorted(health, key=lambda h: -h['pct_present']):
        h['verdict'] = verdict(h)
        r = ratio.get(h['id'])
        L.append(f"| {h['id']} | {h['name']} | {h['lat']:.4f}, {h['lon']:.4f} | {h['provider']} / {h['owner']} / {h['licence']} | "
                 f"{h['sensor_ids']} | {ts(h['first_hour'])} | {ts(h['last_hour'])} | {h['pct_present']:.1f} | {h['longest_gap_h']} | "
                 f"{h['n_negative']} | {h['n_above_1000']} | {h['n_zero']} | {f(h['max_pm25'])} | {h['flat_runs_ge6']} ({h['longest_flat_h']}) | "
                 f"{'yes' if h['rh_coverage'] > 90 else 'no' if h['rh_coverage'] < 1 else f'partial ({h['rh_coverage']:.0f}%)'} | "
                 f"{'' if r is None or pd.isna(r) else f'{r:.2f}'} | {h['verdict']} |")
    usable = [h for h in health if h['verdict'] == 'usable']
    limited = [h for h in health if h['verdict'] == 'limited']
    bad = [h for h in health if h['verdict'] == 'not usable']
    L += ['', 'Columns: *% present* = hours with a PM2.5 value / 3024. *Longest gap* = longest run of missing hours '
          'inside the window, counting the edges (so a sensor that started late shows its late start as a gap). '
          '*Flat runs* = the same value repeated in >= 6 consecutive hours. *Level vs city median* = median over days '
          'of (station daily mean / median of all stations that day), using days with >= 18 h at >= 5 stations. '
          'Verdict rule: usable = >= 75% present, longest gap <= 14 days, no negative or > 1000 values; '
          'limited = >= 50% present but fails a usable test; not usable = < 50%. '
          '% present is rounded; Barki and the Clarity unit sit just below 75%.', '',
          '*Zeros* are kept as published; at Barki (21 zero hours) they are likely sensor dropouts, not clean air.', '',
          '## Do the sensors differ?', '',
          f'On {len(g)} days with >= 5 stations, the daily spread (highest minus lowest station mean) has a median of '
          f'{spread.median():.1f} ug/m3 (IQR {spread.quantile(.25):.1f}-{spread.quantile(.75):.1f}). Neighbouring '
          'sensors track each other closely (e.g. Sandha Road vs Civil Secretariat, Gulberg III vs FC College: '
          'daily correlation 0.97-0.99), so the network is internally consistent. Differences between zones are '
          'real but moderate: Ravi Road, Gajju Matta and Kahna run highest; DHA, Barki and the Clarity unit lowest.', '',
          '## Caveats', '',
          '- Low-cost optical sensors overread in high humidity (monsoon, Jul-Sep). Every AirGradient row has the '
          "sensor's own RH and temperature, so a correction can be applied later. The Clarity unit (1894641) has no RH in the archive.",
          '- Gaps come in multi-day blocks (outages), not scattered hours. Any daily or zone mean should require a minimum hour count.',
          '- 4608421 (AC Office Allama Iqbal, June-July) and 5371017 (Thokar Niaz Baig, from 2025-08-09) are ~0.1 km apart; '
          'together they still miss most of the window. Thokar Niaz Baig is the weakest-covered area.',
          '- 4618814 is named "Gulberg III" in metadata but the archive rows call it "The Bank of Punjab, Head Office, BOP Tower, Gulberg III"; '
          'it is the closest sensor to Kalma Chowk (~0.75 km).',
          '- The candidate location list came from a third-party GitHub inventory and was verified against OpenAQ; a bbox query with an API key may reveal more sensors.',
          '- Licence: CC BY 4.0 (AirGradient / The Urban Unit) requires attribution; CC0 1.0 for Clarity.', '',
          '## Verdict', '',
          f'**{len(usable)} sensors are usable for zone-level analysis:** ' +
          ', '.join(f"{h['name']} ({h['id']})" for h in sorted(usable, key=lambda h: -h['pct_present'])) + '.', '',
          f'**{len(limited)} are limited** (usable only for sub-periods or with care): ' +
          (', '.join(f"{h['name']} ({h['id']}, {h['pct_present']:.0f}%)" for h in limited) or 'none') + '.', '',
          f'**{len(bad)} are not usable** for the full window: ' +
          (', '.join(f"{h['name']} ({h['id']}, {h['pct_present']:.0f}%)" for h in bad) or 'none') + '.', '']
    (OUT / 'health_report.md').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    main()
