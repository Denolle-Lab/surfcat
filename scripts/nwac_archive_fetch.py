"""NWAC avalanche reports from before the avalanche.org platform (nwac.us/avalanches/<date>_<slug>/,
2021-2023), which the live site no longer serves: every page the Wayback Machine holds.

Each page has the observer's map pin (data-lat / data-lng), occurrence date (time in brackets
when known), location, comments, number of avalanches, aspect, start zone elevation, D size,
type, trigger, vertical fall and media.

    python scripts/nwac_archive_fetch.py
Out: data/reference/nwac/archive/<slug>.html (cache), data/reference/nwac/archive.csv
"""
import html
import json
import os
import re
import time
import urllib.request

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'reference', 'nwac')
CACHE = os.path.join(OUT, 'archive')
CDX = ('https://web.archive.org/cdx/search/cdx?url=nwac.us/avalanches/*&output=json&fl=original,timestamp'
       '&filter=statuscode:200&collapse=urlkey&limit=5000')
PAGE = 'https://web.archive.org/web/{ts}id_/{url}'
HEAD = {'User-Agent': 'Mozilla/5.0 (research script)'}
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959),
           'baker': (48.7768, -121.8144), 'adams': (46.2024, -121.4909), 'glacierpeak': (48.1125, -121.1139)}
FIELDS = ['Observer', 'Occurrence Date', 'Location', 'Comments', '# of Avys', 'Aspect', 'Start Zone Elev', 'Size',
          'Type', 'Trigger', 'Vertical Fall']


def get(url, path):
    if not os.path.exists(path):
        for k in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=60) as r:
                    open(path, 'wb').write(r.read())
                break
            except Exception:  # noqa: BLE001
                time.sleep(5 * (k + 1))
        time.sleep(1.0)
    return open(path, encoding='utf-8', errors='ignore').read() if os.path.exists(path) else None


def text(s):
    return html.unescape(re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s))).strip()


def parse(s):
    s = re.sub(r'<!--.*?-->', '', s, flags=re.S)
    row = {}
    m = re.search(r'data-lat="(-?[\d.]+)"\s+data-lng="(-?[\d.]+)"', s)
    row['lat'], row['lon'] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    for f in FIELDS:
        m = re.search(r'<h5>' + re.escape(f) + r':</h5>(.*?)(?=<h5>|</div>|<h4)', s, flags=re.S)
        row[f] = text(m.group(1)) if m else None
    row['n_media'] = len(re.findall(r'<figure class="image-frame">', s))
    return row


def km(lat, lon, lat0, lon0):
    return np.hypot((lon - lon0) * 111.32 * np.cos(np.radians(lat0)), (lat - lat0) * 110.57)


def main():
    os.makedirs(CACHE, exist_ok=True)
    idx = os.path.join(CACHE, '_cdx.json')
    get(CDX, idx)
    rows = []
    for url, ts in json.load(open(idx))[1:]:
        slug = url.rstrip('/').split('/')[-1]
        if not re.match(r'\d{8}_', slug):
            continue
        s = get(PAGE.format(ts=ts, url=url), os.path.join(CACHE, f'{slug}.html'))
        if s is None:
            continue
        rows.append(dict(slug=slug, url=url, wayback_ts=ts, **parse(s)))
    df = pd.DataFrame(rows)
    df = df.rename(columns={'Occurrence Date': 'occurrence', '# of Avys': 'number', 'Start Zone Elev': 'elevation',
                            'Vertical Fall': 'vertical_fall'})
    df.columns = [c.lower().replace(' ', '_') for c in df.columns]
    occ = df.occurrence.fillna('').str.replace(r'\(.*?\)', '', regex=True).str.strip()
    t = pd.to_datetime(occ, errors='coerce')
    df['date'] = t.dt.date
    df['time'] = np.where(occ.str.contains(r'\d{1,2}:\d{2}'), t.dt.strftime('%H:%M'), None)
    df['d_num'] = pd.to_numeric(df['size'].str.extract(r'D(\d(?:\.\d)?)')[0], errors='coerce')
    d = np.stack([km(df.lat, df.lon, *SUMMITS[v]) for v in SUMMITS], axis=1)
    ok = np.isfinite(d).all(axis=1)
    df['volcano'] = np.where(ok, np.array(list(SUMMITS))[np.argmin(np.where(np.isfinite(d), d, np.inf), axis=1)], None)
    df['summit_km'] = np.where(ok, np.nanmin(np.where(np.isfinite(d), d, np.inf), axis=1), np.nan).round(2)
    df.to_csv(os.path.join(OUT, 'archive.csv'), index=False)
    print(len(df), 'archived reports', min(df.date.dropna()), '->', max(df.date.dropna()))
    near = df[df.summit_km <= 20]
    print(pd.crosstab(near.volcano, near.d_num.fillna(-1)).to_string())


if __name__ == '__main__':
    main()
