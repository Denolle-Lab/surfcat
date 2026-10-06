"""Fetch the earthquake-bank clips (data/eq_bank/targets.csv) from PNWstore.

Same archive and same day-boundary handling as the su clips
(scripts/legacy_su/fetch_su_waveforms_pnwstore.py).  One mseed per target;
existing files are skipped, so re-running resumes.  Needs the `surface`
conda env (pnwstore).

Writes: data/eq_bank/mseed/<net>.<sta>.<band>__<evid>.mseed
        data/eq_bank/fetch_log.csv
Usage:  python scripts/fetch_eq_bank_pnwstore.py [--limit N] [--workers 8]
"""
import argparse
import os
import warnings
from multiprocessing import Pool

import pandas as pd

warnings.filterwarnings('ignore')
from obspy import Stream, UTCDateTime                 # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = os.path.join(REPO, 'data', 'eq_bank')
OUT = os.path.join(BANK, 'mseed')
_client = None


def fetch(client, net, sta, chan, t0, t1):
    """One window in per-day pieces (PNWstore raises across midnight)."""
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


def work(r):
    global _client
    if _client is None:
        from pnwstore.mseed import WaveformClient
        _client = WaveformClient()
    path = os.path.join(OUT, f'{r["net"]}.{r["sta"]}.{r["band"]}__{r["evid"]}.mseed')
    base = dict(evid=r['evid'], net=r['net'], sta=r['sta'], band=r['band'], path=path)
    if os.path.exists(path):
        return dict(base, status='cached')
    try:
        st = fetch(_client, r['net'], r['sta'], r['band'] + '*',
                   UTCDateTime(r['starttime']), UTCDateTime(r['endtime']))
    except Exception as e:                            # noqa: BLE001
        return dict(base, status='error', error=str(e).splitlines()[0][:100])
    if not len(st):
        return dict(base, status='empty')
    st.write(path, format='MSEED')
    return dict(base, status='ok', n_traces=len(st))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv(os.path.join(BANK, 'targets.csv'))
    if args.limit:
        t = t.sample(args.limit, random_state=0)
    rows = []
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(work, t.to_dict('records'), chunksize=4), 1):
            rows.append(row)
            if i % 250 == 0:
                print(f'{i}/{len(t)}', pd.Series([x['status'] for x in rows]).value_counts().to_dict(),
                      flush=True)
    log = pd.DataFrame(rows)
    log.to_csv(os.path.join(BANK, 'fetch_log.csv'), index=False)
    print(log.status.value_counts().to_string())


if __name__ == '__main__':
    main()
