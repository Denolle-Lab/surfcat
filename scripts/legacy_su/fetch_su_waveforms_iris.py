"""IRIS fallback for the targets PNWstore could not supply.

PNWstore is the primary source, but its 2023 volume is unmounted
(/auto/pnwstore1-wd09) and it has no index past 2023, so roughly a thousand
events are missing purely for archive-plumbing reasons rather than because
the data does not exist.  Those are fetched here over FDSN.

IRIS rate-limits: a burst of requests comes back as HTTP 422, which looks
like "no data" but is not.  Every non-'no data' failure is therefore retried
with a backoff, and only a clean "No data available" is recorded as absent.

Usage:
    python scripts/fetch_su_waveforms_iris.py --limit 40      # pilot
    python scripts/fetch_su_waveforms_iris.py
Writes: data/su_waveforms/<orid>/... (same layout as the PNWstore fetch)
        data/su_retrieval_log_iris.csv
"""
import argparse
import os
import time
import warnings

import pandas as pd

warnings.filterwarnings('ignore')
from obspy import Stream, UTCDateTime                 # noqa: E402
from obspy.clients.fdsn import Client                 # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TGT = os.path.join(REPO, 'data', 'su_retrieval_targets.csv')
PNW_LOG = os.path.join(REPO, 'data', 'su_retrieval_log.csv')
WFDIR = os.path.join(REPO, 'data', 'su_waveforms')
LOG = os.path.join(REPO, 'data', 'su_retrieval_log_iris.csv')

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int, default=None)
ap.add_argument('--sleep', type=float, default=0.3, help='pause between requests')
ap.add_argument('--retries', type=int, default=4)
args = ap.parse_args()

t = pd.read_csv(TGT)
done = pd.read_csv(PNW_LOG)
got = set(zip(done.loc[done.status.isin(['ok', 'cached']), 'orid'],
              done.loc[done.status.isin(['ok', 'cached']), 'sta']))
todo = t[[(o, s) not in got for o, s in zip(t.orid, t.sta)]].copy()
if args.limit:
    todo = todo.sample(args.limit, random_state=0)

print(f'{len(todo):,} station-picks across {todo.orid.nunique():,} events not supplied by PNWstore')
client = Client('IRIS', timeout=60)
rows = []
for i, (_, r) in enumerate(todo.iterrows(), 1):
    evdir = os.path.join(WFDIR, str(r.orid))
    stamp = str(r.pick_time).replace(' ', 'T').replace(':', '')
    path = os.path.join(evdir, f'{r.net}.{r.sta}.{r.seedchan[:2]}__{stamp}.mseed')
    if os.path.exists(path):
        rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status='cached', path=path))
        continue
    st, status, err = Stream(), 'error', ''
    for attempt in range(args.retries):
        try:
            st = client.get_waveforms(r.net, r.sta, '*', r.seedchan[:2] + '*',
                                      UTCDateTime(r.starttime), UTCDateTime(r.endtime))
            status = 'ok' if len(st) else 'empty'
            break
        except Exception as e:                        # noqa: BLE001
            err = str(e).splitlines()[0][:90]
            if 'No data available' in str(e):
                status = 'no_data'
                break
            time.sleep(2 ** attempt)                  # 422 is throttling, not absence
    if status == 'ok':
        st.merge(method=1, fill_value=None)
        st = st.split()
        os.makedirs(evdir, exist_ok=True)
        st.write(path, format='MSEED')
        rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status='ok', n_traces=len(st),
                         sampling_rate=st[0].stats.sampling_rate, path=path))
    else:
        rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status=status, error=err))
    time.sleep(args.sleep)
    if i % 50 == 0:
        ok = sum(x['status'] in ('ok', 'cached') for x in rows)
        print(f'  {i}/{len(todo)}  ok={ok}', flush=True)

log = pd.DataFrame(rows)
log.to_csv(LOG, index=False)
print(f'\nattempted {len(log)} -> {os.path.relpath(LOG, REPO)}')
print(log.status.value_counts().to_string())
print(f"\nnew events recovered: {log[log.status.isin(['ok', 'cached'])].orid.nunique():,}")
