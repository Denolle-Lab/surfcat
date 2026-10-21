"""Wes Thelen's surface-flow catalog as one table: event start / end (UTC), volcano, remark.

Source: docs/surfaceFlows_thelen_20250821.xlsx (shared privately by Wes; NOT committed: he asked
to be told before it is passed on), tabs Mount Rainier, Mount St. Helens, Mount Hood, Adams,
Shasta. Times are UTC (they match the seismic onsets of the NWAC / ESEC events checked in
section 28). Rows without a time are kept with t_start = NaT.

Run in the roses_2021 env (openpyxl):
    ~/miniconda3/envs/roses_2021/bin/python scripts/wes_catalog.py
Out: data/reference/wes/wes_events.csv (gitignored, like all of data/)
"""
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'docs', 'surfaceFlows_thelen_20250821.xlsx')
OUT = os.path.join(REPO, 'data', 'reference', 'wes')
TABS = {'Mount Rainier': ('rainier', 'Time Start', 'Time End', 'Remarks'),
        'Mount St. Helens': ('sthelens', 'Time', 'Unnamed: 2', 'Remarks'),
        'Mount Hood': ('hood', 'Time', 'Unnamed: 2', 'Remarks'),
        'Adams': ('adams', 'Start', 'End', 'Notes'),
        'Shasta': ('shasta', 'Start', 'End', 'Notes')}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for tab, (volc, c0, c1, cr) in TABS.items():
        d = pd.read_excel(SRC, sheet_name=tab)
        day = pd.to_datetime(d.Date, errors='coerce').dt.strftime('%Y-%m-%d')
        t0 = pd.to_datetime(day + ' ' + d[c0].astype(str), errors='coerce')
        t1 = pd.to_datetime(day + ' ' + d[c1].astype(str), errors='coerce')
        t1 = t1.where(t1 >= t0, t1 + pd.Timedelta(days=1))           # end after midnight
        rows.append(pd.DataFrame(dict(volcano=volc, date=day, t_start=t0, t_end=t1, remark=d[cr].astype(str))).dropna(subset=['date']))
    w = pd.concat(rows, ignore_index=True).sort_values(['volcano', 't_start'])
    w.to_csv(os.path.join(OUT, 'wes_events.csv'), index=False)
    print(w.groupby('volcano').agg(n=('date', 'size'), timed=('t_start', 'count'), first=('date', 'min'), last=('date', 'max')).to_string())


if __name__ == '__main__':
    main()
