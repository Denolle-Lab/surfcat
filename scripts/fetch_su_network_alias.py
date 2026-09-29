"""Refetch su clips that PNWstore holds under a different network code.

The 2026-09-21 retrieval asked PNWstore and then EarthScope for each pick's
own net.sta.  786 station-picks came back empty from both.  An audit on
2026-09-29 found 403 of them are UW.SEP picks whose 2005-2011 data PNWstore
files as CC.SEP, plus 5 where the same net and band are indexed and the
first fetch simply failed.  The rest are real gaps in both archives.

For each no-data pick this looks up, in the PNWstore index, which network
holds the pick's station and band at the pick time, and fetches from there.
The file keeps the pick's network in its name, so it joins su_picks.txt the
same way as every other clip; the traces inside keep their true network, and
the log records which one was used.

Usage:  python scripts/fetch_su_network_alias.py
Writes: <phasenet-retrain>/data/su_waveforms/<orid>/<pick net>.<sta>.<band>__<time>.mseed
        <phasenet-retrain>/data/su_retrieval_log_alias.csv
"""
import os
import sqlite3
import warnings

import pandas as pd

warnings.filterwarnings('ignore')
from obspy import Stream, UTCDateTime, read                # noqa: E402
from pnwstore.mseed import WaveformClient              # noqa: E402

PR = '/home/ak287/phasenet-retrain/data'
WFDIR = os.path.join(PR, 'su_waveforms')
LOG = os.path.join(PR, 'su_retrieval_log_alias.csv')
INDEX = '/data/wsd01/PNWstore_sqlite/{}.sqlite'


def fetch(client, net, sta, chan, t0, t1):
    """One window in per-day pieces, as in legacy_su/fetch_su_waveforms_pnwstore.py.

    Copied rather than imported: that script runs its whole retrieval at
    import time and rewrites su_retrieval_log.csv.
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


def holders(con, sta, band, t):
    """Networks with sta.band* indexed across time t."""
    ts = t.strftime('%Y-%m-%dT%H:%M:%S')
    q = con.execute('select distinct network from tsindex where station=? and channel like ? '
                    'and starttime<=? and endtime>=?', (sta, band + '%', ts, ts))
    return sorted(n for (n,) in q)


def main():
    iris = pd.read_csv(os.path.join(PR, 'su_retrieval_log_iris.csv'))
    tgt = pd.read_csv(os.path.join(PR, 'su_retrieval_targets.csv'), parse_dates=['pick_time'])
    nd = iris.loc[iris.status == 'no_data', ['orid', 'net', 'sta']].merge(
        tgt, on=['orid', 'net', 'sta'])
    print(f'{len(nd)} no-data station-picks')

    client = WaveformClient()
    cons, rows = {}, []
    for r in nd.itertuples():
        y = r.pick_time.year
        if y not in cons:
            cons[y] = sqlite3.connect(INDEX.format(y))
        band = r.seedchan[:2]
        nets = holders(cons[y], r.sta, band, r.pick_time)
        if not nets:
            continue
        src = r.net if r.net in nets else nets[0]
        stamp = str(r.pick_time).replace(' ', 'T').replace(':', '')
        path = os.path.join(WFDIR, str(r.orid), f'{r.net}.{r.sta}.{band}__{stamp}.mseed')
        row = dict(orid=r.orid, net=r.net, sta=r.sta, source_net=src, band=band,
                   kind='retry' if src == r.net else 'network_alias')
        if os.path.exists(path):
            st, status = read(path, headonly=True), 'cached'
        else:
            st, status = fetch(client, src, r.sta, band + '*',
                               UTCDateTime(r.starttime), UTCDateTime(r.endtime)), 'ok'
            if len(st):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                st.write(path, format='MSEED')
        if len(st):
            rows.append(dict(row, status=status, n_traces=len(st),
                             channels=','.join(sorted({tr.id for tr in st})),
                             sampling_rate=st[0].stats.sampling_rate, path=path))
        else:
            rows.append(dict(row, status='empty'))

    log = pd.DataFrame(rows)
    log.to_csv(LOG, index=False)
    print(log.groupby(['kind', 'source_net', 'status']).size().to_string())


if __name__ == '__main__':
    main()
