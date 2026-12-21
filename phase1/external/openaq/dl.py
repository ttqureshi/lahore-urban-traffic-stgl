"""Download OpenAQ daily archive files (anonymous S3, no key) for the study window.

Reads ../../output/external/openaq/locations_meta.json (from find_locations.py), keeps
locations inside the bbox whose first/last dates overlap the window, and downloads
records/csv.gz/locationid=<id>/year=2025/month=<MM>/location-<id>-<YYYYMMDD>.csv.gz
into ../../output/external/openaq/raw/<id>/. Existing files are skipped.

Run:  python -I dl.py
"""
import json, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / 'output' / 'external' / 'openaq'
RAW = OUT / 'raw'
BUCKET = 'https://openaq-data-archive.s3.amazonaws.com'
UA = {'User-Agent': 'generic-research-client'}
D0, D1 = '20250611', '20251014'  # file dates (Pakistan local days), inclusive


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def main():
    meta = json.loads((OUT / 'locations_meta.json').read_text())
    locs = [r for r in meta if r.get('inbbox') and r.get('first')
            and r['first'][:10] <= '2025-10-14' and r['last'][:10] >= '2025-06-11']
    jobs = []
    for r in locs:
        for month in ('06', '07', '08', '09', '10'):
            listing = get(f'{BUCKET}/?list-type=2&prefix=records/csv.gz/locationid={r["id"]}/year=2025/month={month}/').decode()
            for key in re.findall(r'<Key>([^<]*)</Key>', listing):
                d = re.search(r'-(\d{8})\.csv\.gz$', key)
                if d and D0 <= d.group(1) <= D1:
                    jobs.append((r['id'], key))
    print(f'{len(locs)} locations, {len(jobs)} files')

    def fetch(job):
        lid, key = job
        dest = RAW / str(lid) / key.rsplit('/', 1)[1]
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(get(f'{BUCKET}/{key}'))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch, jobs))
    print('done')


if __name__ == '__main__':
    main()
