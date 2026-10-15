"""Per-event notes from the ESEC catalog (EarthScope portal): how each reference location was
determined, plus references. Each event has
https://data.earthscope.org/archive/seismology/products/esec/events/<id>/<id>_DB.json
with tables events, information (Note), reference, photos, stations.

Fetches every event in data/esec_loc/event_verification.csv (cached in
data/reference/esec_db/<id>.json) and flags how the location was set from the note text.
Note: events.Crown*/Tip* in these files are what events.csv calls top*/toe*.

    python scripts/esec_fetch_notes.py
Out: data/reference/esec_notes.csv
"""
import json
import os
import re
import urllib.request

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(REPO, 'data', 'reference', 'esec_db')
URL = 'https://data.earthscope.org/archive/seismology/products/esec/events/{i}/{i}_DB.json'
FLAGS = {'seismic_loc': r'amplitude-based|seismic location',
         'imagery_photo': r'google earth|planet|imagery|satellite|photo|flickr|lidar|video',
         'stated_rough': r'uncertain|rough|approximat'}


def fetch(i):
    p = os.path.join(CACHE, f'{i}.json')
    if not os.path.exists(p):
        with urllib.request.urlopen(URL.format(i=i), timeout=30) as r:
            open(p, 'wb').write(r.read())
    return json.load(open(p))


def clean(xs):
    return [x for x in xs if x and x != 'None']


def main():
    os.makedirs(CACHE, exist_ok=True)
    ids = pd.read_csv(os.path.join(REPO, 'data/esec_loc/event_verification.csv')).eventid
    rows = []
    for i in ids:
        d = fetch(i)
        notes = clean(d.get('information', {}).get('Note', []))
        refs = clean(d.get('reference', {}).get('ShortRef', []))
        ev = d.get('events', {})
        t = ' '.join(notes).lower()
        row = dict(eventid=i, n_notes=len(notes), notes=' || '.join(notes), refs='; '.join(refs),
                   crown_lat=(clean(ev.get('CrownLat', [])) or [None])[0], crown_lon=(clean(ev.get('CrownLon', [])) or [None])[0])
        row.update({k: bool(re.search(p, t)) for k, p in FLAGS.items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(REPO, 'data/reference/esec_notes.csv'), index=False)
    print(len(out), 'events;', out[list(FLAGS)].sum().to_dict(), '; no notes:', int((out.n_notes == 0).sum()))


if __name__ == '__main__':
    main()
