"""NWAC validation set: large single avalanches near Rainier / St Helens / Hood whose time is
known well enough to find the seismic signal.

From data/reference/nwac/avalanches.csv (scripts/nwac_fetch.py): D >= 2.5, one avalanche in the
record (number == 1), observer point within 20 km of the summit, and either
  A  the comments give a USGS seismic time (location still from the observer), or
  B  time_known (witnessed or triggered).
NWAC's time field is local wall-clock time stored with a 'Z' suffix (e.g. "12:55 PM" in the
comments = 12:55:00Z, a 06:30 artillery mission = 06:30:00Z), so it is converted from
America/Los_Angeles. Where the comment gives a different time than the field, the comment wins.
Search window: reported time +-30 min (+-60 min when field and comment disagree).

    python scripts/nwac_events.py
Out: data/nwac_loc/candidates.csv
"""
import os
import re

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'nwac_loc')
VOLC = ['rainier', 'sthelens', 'hood']
SEISMIC = r'seism|USGS'
# comment times that differ from the time field (hh:mm, local)
COMMENT_TIME = {'2024-01-17': '15:00', '2025-12-10': '09:00'}
HALF = 30 * 60


def main():
    a = pd.read_csv(os.path.join(REPO, 'data/reference/nwac/avalanches.csv'))
    a = a[a.volcano.isin(VOLC) & (a.summit_km <= 20) & (a.d_num >= 2.5) & (a.number == 1) & a.time.notna()]
    seis = a.comments.fillna('').str.contains(SEISMIC, case=False)
    a = a[seis | (a.time_known == True)].copy()  # noqa: E712
    a['tier'] = ['A' if s else 'B' for s in seis[a.index]]
    rows = []
    for r in a.itertuples():
        hhmm = COMMENT_TIME.get(r.date, r.time[:5])
        local = pd.Timestamp(f'{r.date} {hhmm}').tz_localize('America/Los_Angeles')
        half = 2 * HALF if r.date in COMMENT_TIME else HALF
        t = local.tz_convert('UTC').tz_localize(None)
        rows.append(dict(eventid=f'nwac{r.date.replace("-", "")}_{r.volcano}', tier=r.tier, volcano=r.volcano,
                         name=r.location_name, d_size=r.d_num, trigger=r.trigger, avalanche_type=r.avalanche_type,
                         latitude=r.lat, longitude=r.lon, summit_km=r.summit_km, elevation_ft=r.elevation,
                         local_time=str(local), t_ref=t, search_start=t - pd.Timedelta(seconds=half),
                         search_end=t + pd.Timedelta(seconds=half), nwac_id=r.id,
                         comments=re.sub(r'\s+', ' ', str(r.comments))[:300]))
    ev = pd.DataFrame(rows).sort_values('t_ref').reset_index(drop=True)
    ev.to_csv(os.path.join(OUT, 'candidates.csv'), index=False)
    print(ev[['eventid', 'tier', 'name', 'd_size', 'trigger', 'local_time', 't_ref']].to_string())


if __name__ == '__main__':
    main()
