"""Fetch the su_picks retrieval targets from the local PNWstore archive.

PNWstore is the PNSN's own archive on cascadia (sqlite indices in
/data/wsd01/PNWstore_sqlite, 1980-2023), so this pulls nothing over the
public FDSN web service: it is faster, unthrottled, and it holds station
epochs that IRIS returns 'no data' for.

One mseed file is written per station-pick, named so the pick time and the
orid stay recoverable from the filename alone.  Already-written files are
skipped, so the script is safe to re-run after an interruption.

Usage:
    python scripts/fetch_su_waveforms_pnwstore.py --limit 20      # pilot
    python scripts/fetch_su_waveforms_pnwstore.py                 # everything
Writes: data/su_waveforms/<orid>/<net>.<sta>.<chan>__<pick time>.mseed
        data/su_retrieval_log.csv
"""
import argparse
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings('ignore')
from obspy import Stream, UTCDateTime                 # noqa: E402
from pnwstore.mseed import WaveformClient             # noqa: E402



def fetch(client, net, sta, chan, t0, t1):
    """Fetch one window, in per-day pieces.

    PNWstore is indexed one file per station-day and raises on a request that
    crosses midnight, so a window spanning a day boundary is asked for in
    pieces and stitched.  The merge leaves gaps masked and `split` turns them
    back into separate traces, because MSEED cannot store a masked array and
    filling the gap with zeros would invent data.
    """
    st = Stream()
    day = UTCDateTime(t0.date)
    while day < t1:
        a, b = max(t0, day), min(t1, day + 86400)
        try:
            st += client.get_waveforms(network=net, station=sta, channel=chan,
                                       starttime=a, endtime=b)
        except Exception:                             # noqa: BLE001, S110
            pass
        day += 86400
    if len(st):
        st.merge(method=1, fill_value=None)
        st = st.split()
    return st


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TGT = os.path.join(REPO, 'data', 'su_retrieval_targets.csv')
WFDIR = os.path.join(REPO, 'data', 'su_waveforms')
LOG = os.path.join(REPO, 'data', 'su_retrieval_log.csv')
PNWSTORE_LAST_YEAR = 2023        # sqlite indices stop here

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int, default=None, help='stop after N targets (pilot runs)')
ap.add_argument('--out', default=WFDIR)
ap.add_argument('--log', default=LOG)
args = ap.parse_args()

t = pd.read_csv(TGT)
t['year'] = pd.to_datetime(t.pick_time).dt.year
skipped_year = t[t.year > PNWSTORE_LAST_YEAR]
t = t[t.year <= PNWSTORE_LAST_YEAR]
if len(skipped_year):
    print(f'note: {len(skipped_year)} targets after {PNWSTORE_LAST_YEAR} are not in '
          f'PNWstore and are left out of this run', file=sys.stderr)
if args.limit:
    t = t.head(args.limit)

os.makedirs(args.out, exist_ok=True)
client = WaveformClient()

rows = []
for i, (_, r) in enumerate(t.iterrows(), 1):
    evdir = os.path.join(args.out, str(r.orid))
    stamp = str(r.pick_time).replace(' ', 'T').replace(':', '')
    path = os.path.join(evdir, f'{r.net}.{r.sta}.{r.seedchan[:2]}__{stamp}.mseed')
    if os.path.exists(path):
        rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status='cached', path=path))
        continue
    try:
        st = fetch(client, r.net, r.sta, r.seedchan[:2] + '*',
                   UTCDateTime(r.starttime), UTCDateTime(r.endtime))
        if len(st):
            os.makedirs(evdir, exist_ok=True)
            st.write(path, format='MSEED')
            rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status='ok',
                             n_traces=len(st),
                             seconds=round(sum(tr.stats.npts / tr.stats.sampling_rate
                                               for tr in st), 1),
                             sampling_rate=st[0].stats.sampling_rate, path=path))
        else:
            rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status='empty'))
    except Exception as e:                            # noqa: BLE001
        rows.append(dict(orid=r.orid, net=r.net, sta=r.sta, status='error',
                         error=str(e).splitlines()[0][:100]))
    if i % 100 == 0:
        ok = sum(x['status'] in ('ok', 'cached') for x in rows)
        print(f'  {i}/{len(t)}  ok={ok}', flush=True)

log = pd.DataFrame(rows)
log.to_csv(args.log, index=False)

print(f'\nattempted {len(log)} targets -> {os.path.relpath(args.log, REPO)}')
print(log.status.value_counts().to_string())
got = log[log.status.isin(['ok', 'cached'])]
print(f'\nevents with at least one waveform: {got.orid.nunique():,} of {t.orid.nunique():,}')
if 'seconds' in log:
    print('\nseconds returned per target:')
    print(log.seconds.describe().round(1).to_string())
if (log.status == 'error').any():
    print('\nerrors:')
    print(log[log.status == 'error'].error.value_counts().head(5).to_string())
