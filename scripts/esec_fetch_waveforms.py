"""Waveforms for the ESEC location test: PNW ESEC events (2001+, no flume runs), every
station within RADIUS_KM of the ESEC location, ?H? channels, START-180 s .. START+420 s.

2001-2022 from PNWstore (one request per station, split at midnight); 2023+ from the
EarthScope FDSN service (one bulk request per event). Station coordinates and
elevations come from the FDSN station service.

Run in the `surface` env (has pnwstore):
    ~/miniconda3/envs/surface/bin/python scripts/esec_fetch_waveforms.py
Out: data/esec_loc/{events.csv, stations.csv, fetch_log.csv, waveforms/<eventid>/*.mseed}
"""
import os
import warnings

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client

warnings.filterwarnings('ignore')
from pnwstore.mseed import WaveformClient  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
RADIUS_KM, PRE, POST = 40.0, 180, 420
PNWSTORE_LAST_YEAR = 2022


def dist_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def pnwstore_fetch(client, net, sta, t0, t1):
    st, day = Stream(), UTCDateTime(t0.date)
    while day < t1:
        try:
            st += client.get_waveforms(network=net, station=sta, channel='?H?',
                                       starttime=max(t0, day), endtime=min(t1, day + 86400))
        except Exception:  # noqa: BLE001
            pass
        day += 86400
    if len(st):
        st.merge(method=1, fill_value=None)
        st = st.split()
    return st


def main():
    os.makedirs(os.path.join(OUT, 'waveforms'), exist_ok=True)
    e = pd.read_csv(os.path.join(REPO, 'data/reference/esec_pnw_2001plus.csv'), parse_dates=['start'])
    e = e[~e['type'].str.contains('flume')].reset_index(drop=True)
    e.to_csv(os.path.join(OUT, 'events.csv'), index=False)
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    pnw, fdsn = WaveformClient(), Client('IRIS')  # IRIS shortcut = EarthScope service
    log, inv_rows = [], {}
    for _, r in e.iterrows():
        t = UTCDateTime(r.start.to_pydatetime())
        t0, t1 = t - PRE, t + POST
        d = dist_km(r.latitude, r.longitude, sc.lat.values, sc.lon.values)
        near = sc[d <= RADIUS_KM].assign(dist_km=d[d <= RADIUS_KM])
        wd = os.path.join(OUT, 'waveforms', str(r.eventid))
        os.makedirs(wd, exist_ok=True)
        if t.year <= PNWSTORE_LAST_YEAR:
            st = Stream()
            for s in near.itertuples():
                st += pnwstore_fetch(pnw, s.net, s.sta, t0, t1)
            src = 'pnwstore'
        else:
            bulk = [(s.net, s.sta, '*', '?H?', t0, t1) for s in near.itertuples()]
            try:
                st = fdsn.get_waveforms_bulk(bulk)
            except Exception as ex:  # noqa: BLE001
                print('fdsn fail', r.eventid, repr(ex)[:120], flush=True)
                st = Stream()
            src = 'earthscope'
        for tr in st:
            tr.data = tr.data.astype(np.float32) if tr.data.dtype.kind == 'f' else tr.data
        got = sorted({f'{tr.stats.network}.{tr.stats.station}' for tr in st})
        if len(st):
            st.write(os.path.join(wd, 'event.mseed'), format='MSEED')
        for s in near.itertuples():
            inv_rows.setdefault((s.net, s.sta), t)
        log.append(dict(eventid=r.eventid, name=r['name'], start=str(t), source=src, n_candidates=len(near),
                        n_stations=len(got), n_traces=len(st)))
        print(r.eventid, r['name'], src, len(near), '->', len(got), 'stations', flush=True)
        pd.DataFrame(log).to_csv(os.path.join(OUT, 'fetch_log.csv'), index=False)

    # station coordinates + elevation, for stations that returned data
    have = set()
    for ev in os.listdir(os.path.join(OUT, 'waveforms')):
        p = os.path.join(OUT, 'waveforms', ev, 'event.mseed')
        if os.path.exists(p):
            from obspy import read
            have |= {(tr.stats.network, tr.stats.station) for tr in read(p, headonly=True)}
    srow = []
    for net, sta in sorted(have):
        try:
            inv = fdsn.get_stations(network=net, station=sta, level='station')
            s = inv[0][0]
            srow.append(dict(net=net, sta=sta, lat=s.latitude, lon=s.longitude, elev_m=s.elevation))
        except Exception:  # noqa: BLE001
            m = sc[(sc.net == net) & (sc.sta == sta)]
            if len(m):
                srow.append(dict(net=net, sta=sta, lat=m.lat.iloc[0], lon=m.lon.iloc[0], elev_m=np.nan))
    pd.DataFrame(srow).to_csv(os.path.join(OUT, 'stations.csv'), index=False)
    print('done', len(srow), 'stations', flush=True)


if __name__ == '__main__':
    main()
