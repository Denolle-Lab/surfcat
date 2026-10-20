"""Reference catalogs for the association test (section 27), per continuous-data group
(data/assoc/groups.csv from cont_pick.py):
  esec.csv  ESEC events (start, lat, lon, class) in each group
  su.csv    PNSN su events with at least one pick at the group's stations (su_picks.txt;
            time = earliest such pick, n_sta = group stations picked)
  eq.csv    ComCat earthquakes: within 150 km of the volcano (any magnitude) and M >= 5.5 anywhere
  stations.csv  station coordinates (lat, lon, elev_m) for every group station
Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/assoc_truth.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cont_pick as C  # noqa: E402
import esec_locate as L  # noqa: E402

OUT = C.OUT
CLASS = {'Rock/debris falls': 'falls', 'Rock/ice/debris avalanches and slides': 'rock/ice avalanches',
         'Snow avalanches': 'snow avalanches', 'Lahar/debris flow/outburst flood': 'debris flows / floods'}


def main():
    G = pd.read_csv(os.path.join(OUT, 'groups.csv'))
    ev = pd.read_csv(os.path.join(L.OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    # stations
    sta = pd.read_csv(os.path.join(L.OUT, 'stations.csv'))
    sc = pd.read_csv(os.path.join(L.REPO, 'data/qc/station_coords.csv'))
    sta = pd.concat([sta, sc[~sc.set_index(['net', 'sta']).index.isin(sta.set_index(['net', 'sta']).index)]]).drop_duplicates(['net', 'sta'])
    need = {tuple(s.split('.')) for st in G.stations for s in st.split()}
    sta = sta[[(a, b) in need for a, b in zip(sta.net, sta.sta)]]
    miss = sta.elev_m.isna()
    sta.loc[miss, 'elev_m'] = L.elevation(sta.lat[miss].values, sta.lon[miss].values)
    sta.to_csv(os.path.join(OUT, 'stations.csv'), index=False)
    print('stations', len(sta), 'of', len(need), flush=True)
    # ESEC
    rows = []
    for g in G.itertuples():
        for e in map(int, str(g.events).split()):
            r = ev.loc[e]
            rows.append(dict(group=g.group, eventid=e, name=r['name'], type=r['type'], cls=CLASS.get(r.subtype, r.subtype),
                             time=str(UTCDateTime(r.start.to_pydatetime())), lat=r.latitude, lon=r.longitude))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'esec.csv'), index=False)
    # PNSN su
    su = pd.read_csv(L.SU_PICKS, sep='|', skipinitialspace=True)
    su.columns = [c.strip() for c in su.columns]
    for c in ('net', 'sta', 'etype', 'iphase'):
        su[c] = su[c].astype(str).str.strip()
    su['t'] = pd.to_datetime(su.date.str.strip(), format='%Y/%m/%d %H:%M:%S.%f', errors='coerce').fillna(
        pd.to_datetime(su.date.str.strip(), format='%Y/%m/%d %H:%M:%S', errors='coerce'))
    rows = []
    for g in G.itertuples():
        S = {tuple(s.split('.')) for s in g.stations.split()}
        t0, t1 = pd.Timestamp(g.t0[:19]), pd.Timestamp(g.t1[:19])
        q = su[(su.t >= t0) & (su.t < t1)]
        for evid, h in q.groupby('evid'):
            hs = h[[(a, b) in S for a, b in zip(h.net, h.sta)]]
            if hs.empty:
                continue
            rows.append(dict(group=g.group, evid=evid, time=str(hs.t.min()), n_sta=hs.sta.nunique(), n_sta_all=h.sta.nunique(),
                             picks=' '.join(f'{a}.{b}@{t.isoformat()}' for a, b, t in zip(hs.net, hs.sta, hs.t))))
    S_ = pd.DataFrame(rows)
    S_.to_csv(os.path.join(OUT, 'su.csv'), index=False)
    print('su events', len(S_), (S_.n_sta >= 4).sum() if len(S_) else 0, flush=True)
    # ComCat
    usgs = Client('USGS', timeout=300)
    rows = []
    for g in G.itertuples():
        vla, vlo = C.VOLC.get(g.volc, (None, None))
        if vla is None:
            e = ev.loc[int(str(g.events).split()[0])]
            vla, vlo = e.latitude, e.longitude
        t0, t1 = UTCDateTime(g.t0) - 120, UTCDateTime(g.t1)
        for kw in (dict(latitude=vla, longitude=vlo, maxradius=150 / 111.2), dict(minmagnitude=5.5)):
            for k in range(3):
                try:
                    cat = usgs.get_events(starttime=t0, endtime=t1, **kw)
                    break
                except Exception as ex:  # noqa: BLE001
                    if 'No data' in str(ex) or '204' in str(ex):
                        cat = []
                        break
                    time.sleep(5)
            else:
                cat = []
            for e in cat:
                o = e.preferred_origin() or e.origins[0]
                m = e.preferred_magnitude() or (e.magnitudes[0] if e.magnitudes else None)
                d = float(np.hypot((o.latitude - vla) * 110.57, (o.longitude - vlo) * 111.32 * np.cos(np.radians(vla))))
                rows.append(dict(group=g.group, time=str(o.time), lat=o.latitude, lon=o.longitude, depth_km=(o.depth or 0) / 1000,
                                 mag=m.mag if m else np.nan, dist_km=d, id=str(e.resource_id).split('/')[-1]))
        print(g.group, 'eq', sum(r['group'] == g.group for r in rows), flush=True)
    from obspy.taup import TauPyModel
    tp = TauPyModel('iasp91')
    E = pd.DataFrame(rows).drop_duplicates(['group', 'id'])
    t_p = []
    for r in E.itertuples():                                   # first arrival at the volcano
        if r.dist_km <= 150:
            t_p.append(str(UTCDateTime(r.time) + np.hypot(r.dist_km, r.depth_km) / 6.0))
        else:
            arr = tp.get_travel_times(source_depth_in_km=max(r.depth_km, 0), distance_in_degree=r.dist_km / 111.2, phase_list=['P', 'p', 'Pn', 'Pdiff', 'PKP', 'PKIKP'])
            t_p.append(str(UTCDateTime(r.time) + (arr[0].time if arr else r.dist_km / 8)))
    E['t_p'] = t_p
    E.to_csv(os.path.join(OUT, 'eq.csv'), index=False)


if __name__ == '__main__':
    main()
