"""Waveforms for the NWAC location test (scripts/nwac_events.py): every station within
RADIUS_KM of the volcano summit (not of the NWAC point, which is the reference), ?H? channels,
search window -PRE .. +POST around it so an ESEC-style event window (start -180 .. +420 s)
fits anywhere in the search window. All events are 2023+, so EarthScope FDSN (one bulk request
per event); station coordinates and elevations from the FDSN station service.

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/nwac_fetch_waveforms.py
Out: data/nwac_loc/{stations.csv, fetch_log.csv, waveforms/<eventid>/search.mseed}
"""
import os
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client

warnings.filterwarnings('ignore')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'nwac_loc')
RADIUS_KM, PRE, POST = 40.0, 180, 420
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959)}


def dist_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def main():
    ev = pd.read_csv(os.path.join(OUT, 'candidates.csv'), parse_dates=['search_start', 'search_end'])
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    fdsn = Client('IRIS')  # IRIS shortcut = EarthScope service
    log, have = [], set()
    for r in ev.itertuples():
        t0 = UTCDateTime(r.search_start.to_pydatetime()) - PRE
        t1 = UTCDateTime(r.search_end.to_pydatetime()) + POST
        d = dist_km(*SUMMITS[r.volcano], sc.lat.values, sc.lon.values)
        near = sc[d <= RADIUS_KM]
        wd = os.path.join(OUT, 'waveforms', r.eventid)
        os.makedirs(wd, exist_ok=True)
        p = os.path.join(wd, 'search.mseed')
        if not os.path.exists(p):
            try:
                st = fdsn.get_waveforms_bulk([(s.net, s.sta, '*', '?H?', t0, t1) for s in near.itertuples()])
            except Exception as ex:  # noqa: BLE001
                print('fdsn fail', r.eventid, repr(ex)[:120], flush=True)
                continue
            if len(st):
                st.write(p, format='MSEED')
        got = sorted({(tr.stats.network, tr.stats.station) for tr in read(p, headonly=True)}) if os.path.exists(p) else []
        have |= set(got)
        log.append(dict(eventid=r.eventid, start=str(t0), end=str(t1), n_candidates=len(near), n_stations=len(got)))
        print(r.eventid, len(near), '->', len(got), 'stations', flush=True)
        pd.DataFrame(log).to_csv(os.path.join(OUT, 'fetch_log.csv'), index=False)

    srow = []
    for net, sta in sorted(have):
        try:
            s = fdsn.get_stations(network=net, station=sta, level='station')[0][0]
            srow.append(dict(net=net, sta=sta, lat=s.latitude, lon=s.longitude, elev_m=s.elevation))
        except Exception:  # noqa: BLE001
            m = sc[(sc.net == net) & (sc.sta == sta)]
            if len(m):
                srow.append(dict(net=net, sta=sta, lat=m.lat.iloc[0], lon=m.lon.iloc[0], elev_m=np.nan))
    pd.DataFrame(srow).to_csv(os.path.join(OUT, 'stations.csv'), index=False)
    print('done', len(srow), 'stations', flush=True)


if __name__ == '__main__':
    main()
