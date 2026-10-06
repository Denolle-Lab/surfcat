"""ComCat earthquakes around the su picker stations, 2001-2022, for the
earthquake augmentation (earthquakes the picker must learn NOT to pick).

2023+ is the sealed time-holdout test era, so it is never queried.

Output: data/eq_bank/comcat_2001_2022.csv
Usage:  python scripts/su_eq_catalog.py
"""
import os
import re

import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'eq_bank', 'comcat_2001_2022.csv')
EVID = re.compile(r'eventid=([^&]+)')
BOX = dict(minlatitude=41.0, maxlatitude=50.5, minlongitude=-125.5, maxlongitude=-117.0)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    client, rows = Client('USGS'), []
    for year in range(2001, 2023):
        for half in (0, 1):  # 20,000-event FDSN cap per request
            t0 = UTCDateTime(year, 1 + 6 * half, 1)
            t1 = UTCDateTime(year + half, 7 - 6 * half, 1)
            cat = client.get_events(starttime=t0, endtime=t1, minmagnitude=0.5,
                                    eventtype='earthquake', **BOX)
            for ev in cat:
                o = ev.preferred_origin() or ev.origins[0]
                m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
                rows.append(dict(evid=EVID.search(str(ev.resource_id)).group(1),
                                 time=str(o.time), lat=o.latitude, lon=o.longitude,
                                 depth_km=(o.depth or 0) / 1e3,
                                 mag=m.mag if m else None,
                                 mag_type=m.magnitude_type if m else None))
            print(year, half, len(cat), flush=True)
    df = pd.DataFrame(rows).drop_duplicates('evid').sort_values('time')
    df.to_csv(OUT, index=False)
    print(f'{len(df)} events -> {os.path.relpath(OUT, REPO)}')


if __name__ == '__main__':
    main()
