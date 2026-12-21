"""Fetch OpenAQ location metadata without an API key.

The OpenAQ Explorer server-renders each location page
(https://explore.openaq.org/locations/<id>) with the location's metadata embedded.
This script reads candidate ids from candidate_ids.txt, fetches each page, parses
name / coordinates / provider / owner / licence / sensors / first+last dates, and
writes ../../output/external/openaq/locations_meta.json.

Run:  python -I find_locations.py
"""
import json, re, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / 'output' / 'external' / 'openaq'
UA = {'User-Agent': 'generic-research-client'}
BBOX = (74.15, 31.35, 74.55, 31.70)  # lon_min, lat_min, lon_max, lat_max


def fetch(lid):
    req = urllib.request.Request(f'https://explore.openaq.org/locations/{lid}', headers=UA)
    return urllib.request.urlopen(req, timeout=60).read().decode('utf-8', 'replace')


def parse(lid, t):
    m = re.search(r'=\{id:' + str(lid) + r',name:"([^"]*)"(.*?)datetimeLast:\$R\[\d+\]=\{utc:"([^"]*)"', t, re.S)
    if not m:
        return {'id': lid, 'error': 'no data (no datetimeLast on page)'}
    name, body, last = m.groups()

    def g(p):
        x = re.search(p, body)
        return x.group(1) if x else None

    lat, lon = float(g(r'latitude:([-0-9.]+)')), float(g(r'longitude:([-0-9.]+)'))
    return {
        'id': lid, 'name': name.strip(),
        'owner': g(r'owner:\$R\[\d+\]=\{id:\d+,name:"([^"]*)"'),
        'provider': g(r'provider:\$R\[\d+\]=\{id:\d+,name:"([^"]*)"'),
        'isMonitor': g(r'isMonitor:(!0|!1)') == '!0',
        'instrument': g(r'instruments:\$R\[\d+\]=\[\$R\[\d+\]=\{id:\d+,name:"([^"]*)"'),
        'lat': lat, 'lon': lon,
        'license': g(r'licenses:\$R\[\d+\]=\[\$R\[\d+\]=\{id:\d+,name:"([^"]*)"'),
        'first': g(r'datetimeFirst:\$R\[\d+\]=\{utc:"([^"]*)"'), 'last': last,
        'sensors': re.findall(r'\{id:(\d+),name:"[^"]*",parameter:\$R\[\d+\]=\{id:\d+,name:"([^"]*)"', body),
        'inbbox': BBOX[0] <= lon <= BBOX[2] and BBOX[1] <= lat <= BBOX[3],
    }


def main():
    ids = [int(x) for x in (HERE / 'candidate_ids.txt').read_text().split()]
    out = []
    for lid in ids:
        out.append(parse(lid, fetch(lid)))
        time.sleep(0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'locations_meta.json').write_text(json.dumps(out, indent=1))
    print(f'{len(out)} candidates, {sum(1 for r in out if r.get("inbbox"))} in bbox')


if __name__ == '__main__':
    main()
