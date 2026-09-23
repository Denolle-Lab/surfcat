"""Measure what fraction of data/su_retrieval_targets.csv is actually fetchable.

Retrieval is only worth planning around if the data is there, so this probes a
random sample at IRIS before anything is downloaded in bulk.  Failures are
recorded by class (no data / restricted / error) rather than collapsed into one
number, because "no data at IRIS" and "temporary array never archived" call for
different follow-ups.

Usage: python scripts/probe_su_retrieval_availability.py [--n 300] [--seed 0]
Writes: data/su_retrieval_availability.csv
"""
import argparse
import os
import warnings

import pandas as pd

warnings.filterwarnings('ignore')
from obspy import UTCDateTime                       # noqa: E402
from obspy.clients.fdsn import Client               # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TGT = os.path.join(REPO, 'data', 'su_retrieval_targets.csv')
OUT = os.path.join(REPO, 'data', 'su_retrieval_availability.csv')

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=300)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--retries', type=int, default=2)
args = ap.parse_args()

t = pd.read_csv(TGT)
s = t.sample(min(args.n, len(t)), random_state=args.seed)
client = Client('IRIS', timeout=40)

rows = []
for i, (_, r) in enumerate(s.iterrows(), 1):
    loc = '*' if str(r.location) in ('--', 'nan', '') else r.location
    status, ntr, secs, err = 'error', 0, 0.0, ''
    for attempt in range(args.retries):
        try:
            st = client.get_waveforms(r.net, r.sta, loc, r.channel,
                                      UTCDateTime(r.starttime), UTCDateTime(r.endtime))
            ntr = len(st)
            secs = round(sum(tr.stats.npts / tr.stats.sampling_rate for tr in st), 1)
            status = 'ok' if ntr else 'empty'
            break
        except Exception as e:                       # noqa: BLE001
            err = str(e).splitlines()[0][:80]
            status = 'no_data' if 'No data available' in str(e) else 'error'
            if status == 'no_data':
                break
    rows.append(dict(orid=r.orid, year=str(r.pick_time)[:4], net=r.net, sta=r.sta,
                     channel=r.channel, status=status, n_traces=ntr, seconds=secs, error=err))
    if i % 25 == 0:
        print(f'  {i}/{len(s)}', flush=True)

d = pd.DataFrame(rows)
d.to_csv(OUT, index=False)

print(f'\nprobed {len(d)} targets -> {os.path.relpath(OUT, REPO)}')
print('\nstatus:')
print(d.status.value_counts().to_string())
print(f'\navailable: {(d.status == "ok").mean() * 100:.1f}%')
print('\nby network:')
print(pd.crosstab(d.net, d.status).to_string())
print('\nby year:')
print(pd.crosstab(d.year, d.status).to_string())
print('\nworst stations (>=3 probes):')
g = d.groupby('sta').status.agg(n='size', ok=lambda x: (x == 'ok').sum())
g = g[g.n >= 3]
print(g.assign(rate=(g.ok / g.n).round(2)).sort_values('rate').head(12).to_string())
