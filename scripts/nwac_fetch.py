"""NWAC avalanche observations (avalanche.org obs API) as an independent location reference.

The NWAC observations page (nwac.us/observations) loads its avalanche list from
https://api.avalanche.org/obs/v1/public/avalanche_observation/list/ (needs a bbox and the
nwac.us Origin header, as the page's widget sends). Records start 2023-11-15 (the platform
switch); older NWAC reports are not in this API.

Each record: date (+ date_known), time (+ time_known), location_point set by the observer on a
map, D/R size, type, trigger, aspect, elevation (ft), comments, media.

    python scripts/nwac_fetch.py
Out: data/reference/nwac/raw/<year>_p<page>.json (cache), data/reference/nwac/avalanches.csv
"""
import glob
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'reference', 'nwac')
RAW = os.path.join(OUT, 'raw')
URL = 'https://api.avalanche.org/obs/v1/public/avalanche_observation/list/?'
HEAD = {'Origin': 'https://nwac.us', 'Referer': 'https://nwac.us/observations/',
        'User-Agent': 'Mozilla/5.0 (research script)'}
BBOX = '-125.0,44.5,-116.5,49.1'      # WA + northern OR, NWAC's area
YEARS = range(2023, 2027)
PAGE = 100
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959),
           'baker': (48.7768, -121.8144), 'adams': (46.2024, -121.4909), 'glacierpeak': (48.1125, -121.1139)}
KEEP = ['id', 'observation_id', 'status', 'date', 'date_known', 'time', 'time_known', 'location_name',
        'zone_name', 'number', 'd_size', 'r_size', 'avalanche_type', 'trigger', 'cause', 'aspect', 'elevation',
        'width', 'vertical_fall', 'observer_type', 'organization', 'forecaster_verified', 'comments', 'created_at']


def get(year, page):
    p = os.path.join(RAW, f'{year}_p{page}.json')
    if not os.path.exists(p):
        q = {'date[gte]': f'{year}-01-01', 'date[lte]': f'{year}-12-31', 'page': page, 'page_size': PAGE,
             'sort_by': 'date', 'sort_order': 'asc', 'bbox': BBOX, 'center_id[eq]': 'nwac'}
        with urllib.request.urlopen(urllib.request.Request(URL + urllib.parse.urlencode(q), headers=HEAD),
                                    timeout=60) as r:
            open(p, 'wb').write(r.read())
        time.sleep(1.0)
    return json.load(open(p))


def km(lat, lon, lat0, lon0):
    x = (lon - lon0) * 111.32 * np.cos(np.radians(lat0))
    return np.hypot(x, (lat - lat0) * 110.57)


def main():
    os.makedirs(RAW, exist_ok=True)
    for y in YEARS:
        first = get(y, 1)
        for page in range(2, first['pages'] + 1):
            get(y, page)
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, '*.json'))):
        for a in json.load(open(p))['results']:
            row = {k: a.get(k) for k in KEEP}
            loc = a.get('location_point') or {}
            row.update(lat=loc.get('lat'), lon=loc.get('lng'), n_media=len(a.get('media') or []))
            rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates('id')
    d = np.stack([km(df.lat, df.lon, *SUMMITS[v]) for v in SUMMITS], axis=1)
    df['volcano'] = np.array(list(SUMMITS))[np.nanargmin(np.where(np.isnan(d), np.inf, d), axis=1)]
    df['summit_km'] = np.nanmin(d, axis=1).round(2)
    df['d_num'] = pd.to_numeric(df.d_size, errors='coerce')
    df = df.sort_values(['date', 'time']).reset_index(drop=True)
    df.to_csv(os.path.join(OUT, 'avalanches.csv'), index=False)
    print(len(df), 'avalanche records', df.date.min(), '->', df.date.max())
    near = df[df.summit_km <= 20]
    print('within 20 km of a summit:', len(near))
    print(pd.crosstab(near.volcano, near.d_num.fillna(-1)).to_string())


if __name__ == '__main__':
    main()
