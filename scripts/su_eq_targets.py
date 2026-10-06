"""Pick (earthquake, station, band) targets for the earthquake bank.

The bank holds earthquakes the su picker must learn to ignore, recorded on
the same stations and bands as the su training data, so instrument and site
match.  Rules:

- Stations and bands: those with train or dev su traces.  Mt Hood stations
  only appear in test, so they never enter; 2023+ is never queried
  (su_eq_catalog.py), so the sealed test eras stay untouched.
- Years: within the years that station-band has su traces (it was running).
- Quota per station-band: EQ_PER_SU x its su trace count, so the bank follows
  the su station mix; LOCAL_FRAC local, the rest regional (local shortfall
  goes to regional).
    local:    epicentre <= 40 km, M >= 0.5   (volcano-tectonic, the likely
              source of the impulsive dev false positives)
    regional: 40-300 km, M >= 2.5
- Arrivals: iasp91 P and S (TauP).  Catalog-based, so off by a second or two.
- A target whose clip would contain any su pick at that station is dropped,
  since the whole bank is labelled 'no su onset'.
- Split: 10% of events go to dev (by evid hash), the rest train.  dev EQ
  windows feed the eq_fp metric.

Output: data/eq_bank/targets.csv
Usage:  python scripts/su_eq_targets.py
"""
import os
import zlib

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel

from surfcat.pick.split import VOLCANO_STATIONS, read_su_picks
from surfcat.pick.training_set import DATASET, REPO

BANK = os.path.join(REPO, 'data', 'eq_bank')
EQ_PER_SU, LOCAL_FRAC, DEV_FRAC, SEED = 0.5, 0.6, 0.10, 20261002
LOCAL_KM, REGIONAL_KM, LOCAL_M, REGIONAL_M = 40.0, 300.0, 0.5, 2.5
PRE_S, POST_S = 90.0, 150.0     # clip around the predicted P


def station_coords(keys):
    sta = pd.read_csv(VOLCANO_STATIONS).drop_duplicates(['Network', 'Station'])
    out = {(n, s): (la, lo) for n, s, la, lo in
           sta[['Network', 'Station', 'Latitude', 'Longitude']].itertuples(index=False)}
    missing = set(keys) - set(out)
    if missing:
        from obspy.clients.fdsn import Client
        iris = Client('IRIS')
        for n, s in missing:
            try:
                st = iris.get_stations(network=n, station=s, level='station')[0][0]
                out[(n, s)] = (st.latitude, st.longitude)
            except Exception:                       # noqa: BLE001
                print(f'no coordinates for {n}.{s}; skipped')
    return out


def main():
    rng = np.random.default_rng(SEED)
    meta = pd.read_csv(os.path.join(DATASET, 'metadata.csv'))
    meta = meta[meta.split.isin(['train', 'dev'])]
    meta['year'] = meta.trace_start_time.str[:4].astype(int)
    sb = meta.groupby(['station_network_code', 'station_code', 'station_channel_code']) \
        .agg(n=('year', 'size'), y0=('year', 'min'), y1=('year', 'max')).reset_index()
    coords = station_coords(set(zip(sb.station_network_code, sb.station_code)))

    cat = pd.read_csv(os.path.join(BANK, 'comcat_2001_2022.csv'))
    cat['t'] = pd.to_datetime(cat.time.str.rstrip('Z'))
    cat['year'] = cat.t.dt.year
    su = read_su_picks()
    su = su.groupby(['net', 'sta']).pick_time.apply(lambda s: np.sort(s.to_numpy()))
    model = TauPyModel('iasp91')

    rows = []
    for r in sb.itertuples(index=False):
        key = (r.station_network_code, r.station_code)
        if key not in coords:
            continue
        lat, lon = coords[key]
        c = cat[(cat.year >= r.y0) & (cat.year <= r.y1)].copy()
        c['dist_km'] = [gps2dist_azimuth(lat, lon, a, b)[0] / 1e3
                        for a, b in zip(c.lat, c.lon)]
        loc = c[(c.dist_km <= LOCAL_KM) & (c.mag >= LOCAL_M)]
        reg = c[(c.dist_km > LOCAL_KM) & (c.dist_km <= REGIONAL_KM) & (c.mag >= REGIONAL_M)]
        q = int(np.ceil(EQ_PER_SU * r.n))
        nl = min(int(round(LOCAL_FRAC * q)), len(loc))
        nr = min(q - nl, len(reg))
        pick = pd.concat([loc.sample(nl, random_state=rng.integers(2 ** 31)).assign(kind='local'),
                          reg.sample(nr, random_state=rng.integers(2 ** 31)).assign(kind='regional')])
        picks = su.get(key, np.array([], dtype='datetime64[ns]'))
        for e in pick.itertuples(index=False):
            deg = kilometers2degrees(e.dist_km)
            depth = min(max(e.depth_km, 0.0), 600.0)
            arr = model.get_travel_times(depth, deg, phase_list=['p', 'P', 's', 'S'])
            tp = min((a.time for a in arr if a.name.lower() == 'p'), default=None)
            ts = min((a.time for a in arr if a.name.lower() == 's'), default=None)
            if tp is None:
                continue
            p_time = e.t + pd.Timedelta(seconds=tp)
            t0, t1 = p_time - pd.Timedelta(seconds=PRE_S), p_time + pd.Timedelta(seconds=POST_S)
            if ((picks >= np.datetime64(t0)) & (picks <= np.datetime64(t1))).any():
                continue
            dev = zlib.crc32(str(e.evid).encode()) % 1000 < DEV_FRAC * 1000
            rows.append(dict(evid=e.evid, origin_time=e.t, lat=e.lat, lon=e.lon,
                             depth_km=e.depth_km, mag=e.mag, kind=e.kind,
                             dist_km=round(e.dist_km, 1), net=r.station_network_code,
                             sta=r.station_code, band=r.station_channel_code,
                             p_time=p_time,
                             s_time=e.t + pd.Timedelta(seconds=ts) if ts else pd.NaT,
                             starttime=t0, endtime=t1, split='dev' if dev else 'train'))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(BANK, 'targets.csv'), index=False)
    print(f'{len(df)} targets, {df.evid.nunique()} events, '
          f'{df.groupby(["net", "sta"]).ngroups} stations')
    print(df.groupby(['split', 'kind']).size().to_string())


if __name__ == '__main__':
    main()
