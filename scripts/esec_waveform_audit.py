"""Where do stations get lost in the ESEC location test?

For every (event, station within 40 km of the ESEC location) follow the station through
each stage and record the first stage it fails:

  not_operating   no HH/BH/EH channel epoch covering the event in the FDSN inventory
  not_returned    operating, but the archive returned no ?H? data
  no_z / gappy    data returned, but no usable vertical, or < 50 % of the pick window covered
  dead            Z covered but flat (std 0) in the pick window
  no_coords       missing from stations.csv (cannot be located or plotted)
  not_picked      usable, but a4 made no pick in -60..+150 s
  picked_dropped  a4 picked, but the locator did not use it (distance cut / outlier)
  used            a4 pick used in the final 3d_assoc location
Also flags whether the current record-section figure shows the station
(it only plots stations that some method picked).

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/esec_waveform_audit.py
Out: data/esec_loc/waveform_audit.csv, data/esec_loc/inventory_hh.xml (cache)
"""
import os
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client

warnings.filterwarnings('ignore')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
RADIUS_KM, PREF, SEARCH = 40.0, ('HH', 'BH', 'EH'), (-60, 150)
INV = os.path.join(OUT, 'inventory_hh.xml')


def dist_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def epochs(inv):
    """{(net, sta): [(start, end), ...]} for HH/BH/EH channels."""
    ep = {}
    for n in inv:
        for s in n:
            for c in s:
                if c.code[:2] in PREF:
                    ep.setdefault((n.code, s.code), []).append(
                        (c.start_date, c.end_date or UTCDateTime(2100, 1, 1)))
    return ep


def z_quality(st, t):
    """(has_z, coverage, dead) of the preferred-band Z in the pick window."""
    t0, t1 = t + SEARCH[0], t + SEARCH[1]
    band = next((b for b in PREF if st.select(channel=b + 'Z')), None)
    if band is None:
        return False, 0.0, False
    z = st.select(channel=band + 'Z').slice(t0, t1)
    cov = sum(tr.stats.npts / tr.stats.sampling_rate for tr in z) / (t1 - t0)
    d = np.concatenate([tr.data.astype(float) for tr in z]) if len(z) else np.zeros(1)
    return True, min(cov, 1.0), bool(np.std(d) == 0)


def main():
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    coords = set(zip(sta.net, sta.sta))
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv'))
    used = pd.read_csv(os.path.join(OUT, 'picks_used.csv'))
    loc = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    located = set(loc[(loc.variant == '3d_assoc') & loc.err_km.notna()].eventid)

    if not os.path.exists(INV):
        bulk = [(n, s, '*', '?H?', UTCDateTime(2000, 1, 1), UTCDateTime(2026, 1, 1)) for n, s in zip(sc.net, sc.sta)]
        Client('IRIS').get_stations_bulk(bulk, level='channel').write(INV, format='STATIONXML')
    ep = epochs(read_inventory(INV))

    rows = []
    for r in ev.itertuples():
        t = UTCDateTime(r.start.to_pydatetime())
        d = dist_km(r.latitude, r.longitude, sc.lat.values, sc.lon.values)
        near = sc[d <= RADIUS_KM].assign(dist_km=d[d <= RADIUS_KM])
        p = os.path.join(OUT, 'waveforms', str(r.eventid), 'event.mseed')
        st = read(p) if os.path.exists(p) else None
        pe = pk[pk.eventid == r.eventid]
        ue = used[used.eventid == r.eventid]
        for s in near.itertuples():
            key = (s.net, s.sta)
            op = any(a <= t <= b for a, b in ep.get(key, []))
            ss = st.select(network=s.net, station=s.sta) if st is not None else []
            has_z, cov, dead = z_quality(ss, t) if len(ss) else (False, 0.0, False)
            picked = {m: bool(((pe.method == m) & (pe.sta == s.sta) & (pe.net == s.net)).any())
                      for m in ('a4', 'a3', 'analyst')}
            a4_used = bool(((ue.method == 'a4') & (ue.sta == s.sta)).any())
            if len(ss) == 0:
                stage = 'not_returned' if op else 'not_operating'
            elif not has_z:
                stage = 'no_z'
            elif cov < 0.5:
                stage = 'gappy'
            elif dead:
                stage = 'dead'
            elif key not in coords:
                stage = 'no_coords'
            elif not picked['a4']:
                stage = 'not_picked'
            elif not a4_used:
                stage = 'picked_dropped'
            else:
                stage = 'used'
            rows.append(dict(eventid=r.eventid, name=r.name, year=t.year, net=s.net, sta=s.sta,
                             dist_km=round(s.dist_km, 2), in_inventory=key in ep, operating=op,
                             returned=len(ss) > 0, has_z=has_z, z_coverage=round(cov, 3), dead=dead,
                             has_coords=key in coords, a4_picked=picked['a4'], a3_picked=picked['a3'],
                             analyst_picked=picked['analyst'], a4_used=a4_used,
                             in_figure=r.eventid in located and any(picked.values()) and key in coords,
                             stage=stage))
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(OUT, 'waveform_audit.csv'), index=False)

    order = ['not_operating', 'not_returned', 'no_z', 'gappy', 'dead', 'no_coords',
             'not_picked', 'picked_dropped', 'used']
    print('all (event, station) pairs within 40 km:')
    print(a.stage.value_counts().reindex(order, fill_value=0).to_string(), '\n')
    print('by distance bin:')
    print(pd.crosstab(pd.cut(a.dist_km, [0, 10, 20, 30, 40]), a.stage)[[o for o in order if o in a.stage.values]], '\n')
    usable = a[a.stage.isin(['not_picked', 'picked_dropped', 'used'])]
    usable = usable[usable.eventid.isin(located)]
    print(f'located events: usable stations {len(usable)}, shown in figure {usable.in_figure.sum()}, '
          f'hidden {(~usable.in_figure).sum()} (usable but no pick by any method)')
    print('analyst picked but a4 did not:', int((a.analyst_picked & ~a.a4_picked).sum()))
    nr = a[a.stage == 'not_returned']
    print('\nnot_returned by network / source year:')
    print(nr.groupby(['net', nr.year > 2022]).size().unstack(fill_value=0).rename(columns={False: 'pnwstore', True: 'earthscope'}))
    print('\nnot_returned stations (most frequent):')
    print(nr.groupby(['net', 'sta']).size().sort_values(ascending=False).head(15).to_string())


if __name__ == '__main__':
    main()
