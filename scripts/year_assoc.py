"""Associate and locate a year of v4 picks (year_pick.py), plus the time-shift null test.

Stages (assoc in the `assoc` env [GaMMA]; stations, locate, stacorr in `surface` [obspy, PIL]):
  stations   (`surface` env, needs obspy) data/year/stations.csv: lat, lon, elev_m of the 35 QuakeXNet Rainier stations
             (data/assoc/stations.csv, data/qc/station_coords.csv, else IRIS station service; DEM
             elevation where missing).
  assoc K    GaMMA with the section 27 choice (v4 + GaMMA v1.5_t1.0_n4, chosen on dev for ESEC + su
             recall), one UTC day at a time. K = real: the picks as they are. K = null<s>: every
             station's picks of the day moved by its own random offset (1-23 h, seed s, wrapped
             inside the day), so nothing real lines up across stations any more; whatever GaMMA still
             builds is a coincidence. Each station keeps its own pick rate and daily cycle.
  locate K   relocate every associated event with the section 19 locator (3D grid on the DEM,
             free apparent velocity 1.5-3.5 km/s, worst pick dropped while |res| > 3 s), with the
             station corrections in data/year/<YEAR>/stacorr.csv if present. Writes one row per
             event (location, n stations, rms, azimuthal gap) and one row per used pick (residual).
  stacorr    station corrections from the real events: median residual per station over events
             with >= 6 stations, rms <= 1 s, gap <= 180 deg, within 15 km of the summit.

    YEAR=2022 ~/miniconda3/envs/assoc/bin/python scripts/year_assoc.py assoc real
Out: data/year/<YEAR>/assoc/<K>/<day>.csv, data/year/<YEAR>/loc/<K>{,_picks}.csv
"""
import glob
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402

YEAR = int(os.environ.get('YEAR', 2022))
STATIONS = os.path.expanduser('~/pnw_seismic_event_detection/src/mt_rainier_stations.json')


def stations():
    import json
    return [(s['net'], s['sta']) for s in json.load(open(STATIONS))]

YD = os.path.join(L.REPO, 'data', 'year')
OUT = os.path.join(YD, str(YEAR))
CFG = dict(v=1.5, tol=1.0, n=4)
SUMMIT = (46.8529, -121.7604)
NPROC = int(os.environ.get('NPROC', 24))


def station_table():
    a = pd.read_csv(os.path.join(L.REPO, 'data/assoc/stations.csv'))
    b = pd.read_csv(os.path.join(L.REPO, 'data/qc/station_coords.csv'))
    s = pd.concat([a, b]).drop_duplicates(['net', 'sta'])
    want = pd.DataFrame(stations(), columns=['net', 'sta'])
    s = want.merge(s, on=['net', 'sta'], how='left')
    miss = s.lat.isna()
    if miss.any():
        from obspy.clients.fdsn import Client
        inv = Client('IRIS').get_stations(network='CC,UW', station=','.join(s.sta[miss]), level='station')
        co = {(n.code, t.code): (t.latitude, t.longitude, t.elevation) for n in inv for t in n}
        for i in s.index[miss]:
            if (s.net[i], s.sta[i]) in co:
                s.loc[i, ['lat', 'lon', 'elev_m']] = co[(s.net[i], s.sta[i])]
    m = s.elev_m.isna() & s.lat.notna()
    s.loc[m, 'elev_m'] = L.elevation(s.lat[m].values, s.lon[m].values)
    os.makedirs(YD, exist_ok=True)
    s.to_csv(os.path.join(YD, 'stations.csv'), index=False)
    print(s.to_string(), flush=True)


def load_day(path, kind):
    p = pd.read_csv(path)
    if not len(p):
        return p
    p['id'] = p.net + '.' + p.sta
    p['t'] = pd.to_datetime(p.time.str.replace('Z', ''), utc=True, format='mixed').astype('int64') / 1e9
    day0 = pd.Timestamp(os.path.basename(path)[:10], tz='UTC').timestamp()
    if kind.startswith('null'):
        seed = int(kind[4:]) * 1000 + int(pd.Timestamp(os.path.basename(path)[:10]).dayofyear)
        rng = np.random.default_rng(seed)
        off = {s: rng.uniform(3600, 82800) for s in sorted(p.id.unique())}
        p['t'] = day0 + np.mod(p.t - day0 + p.id.map(off), 86400)
    p['ts'] = pd.to_datetime(p.t, unit='s', utc=True)
    return p.sort_values('t').reset_index(drop=True)


def assoc_day(args):
    path, kind = args
    dst = os.path.join(OUT, 'assoc', kind, os.path.basename(path))
    if os.path.exists(dst):
        return
    from assoc_run import fmt, run_gamma
    p = load_day(path, kind)
    st = pd.read_csv(os.path.join(YD, 'stations.csv'))
    st['id'] = st.net + '.' + st.sta
    st = st[st.id.isin(p.id.unique()) if len(p) else []]
    st = st.assign(site=st.lat.round(3).astype(str) + st.lon.round(3).astype(str)).drop_duplicates('site').reset_index(drop=True)
    p = p[p.id.isin(st.id)].reset_index(drop=True) if len(p) else p   # co-located pairs (UW.LON/LO2) count once
    E = run_gamma(p, st, CFG) if len(p) and len(st) >= CFG['n'] else fmt([])
    E.to_csv(dst + '.tmp', index=False)
    os.replace(dst + '.tmp', dst)


def assoc_main(kind):
    os.makedirs(os.path.join(OUT, 'assoc', kind), exist_ok=True)
    days = sorted(glob.glob(os.path.join(OUT, 'picks', '*.csv')))
    with Pool(NPROC) as pool:
        for i, _ in enumerate(pool.imap_unordered(assoc_day, [(d, kind) for d in days])):
            if i % 20 == 0:
                print(kind, i, '/', len(days), flush=True)


def gap(az):
    a = np.sort(np.mod(az, 360))
    return float(np.max(np.diff(np.concatenate([a, [a[0] + 360]])))) if len(a) else 360.0


_STA = _CORR = None


def locate_event(args):
    """One associated event -> (event row, pick rows) or None. Same steps as assoc_eval.relocate."""
    j, picks = args
    rows = []
    for tok in str(picks).split():
        sid, t = tok.split('@')
        net, s = sid.split('.')
        rows.append(dict(net=net, sta=s, t=pd.Timestamp(t).timestamp()))
    p = pd.DataFrame(rows).merge(_STA, on=['net', 'sta']).sort_values('t').drop_duplicates('sta')
    if len(p) < L.MIN_STA:
        return None
    t_ref = p.t.min()
    p['t_obs'] = p.t - t_ref
    p['corr'] = p.sta.map(_CORR).fillna(0.0) if _CORR is not None else 0.0
    p['t'] = p.t_obs - p['corr']
    lat0, lon0 = SUMMIT
    x, y = L.km_xy(p.lat.values, p.lon.values, lat0, lon0)
    p = p.assign(x=x, y=y, z=p.elev_m.values / 1000)
    first = p.head(4)
    cx, cy = first.x.median(), first.y.median()
    p = p[np.hypot(p.x - cx, p.y - cy) <= L.MAX_DIST]
    if len(p) < L.MIN_STA:
        return None
    ax = np.arange(-25, 25.01, 0.25)
    gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
    gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))) / 1000
    b, st = L.robust(p[['sta', 'x', 'y', 'z', 't']].reset_index(drop=True), (gx, gy, gz), L.VELS)
    ok = len(st) >= L.MIN_STA and np.abs(st.res).max() <= L.MAX_RES
    az = np.degrees(np.arctan2(st.x - b['x'], st.y - b['y']))
    ev = dict(j=j, ok=ok, t0=t_ref + b['t0'], lat=lat0 + b['y'] / 110.57, lon=lon0 + b['x'] / (111.32 * np.cos(np.radians(lat0))),
              x=b['x'], y=b['y'], v=b['v'], dist_summit_km=float(np.hypot(b['x'], b['y'])), n_assoc=len(rows), n_sta=len(st),
              rms=float(np.sqrt(np.mean(st.res ** 2))), gap=gap(az.values), stations=' '.join(st.sta))
    pk = st[['sta', 'res']].assign(j=j)
    return ev, pk


def merge_split(E, dt=10.0):
    """GaMMA sometimes splits one event into two with origin times < 1 s apart; merge origins
    closer than dt s (picks united, one pick per station kept later by the locator)."""
    E = E.assign(_t=pd.to_datetime(E.time, utc=True, format='mixed').astype('int64') / 1e9).sort_values('_t').reset_index(drop=True)
    grp = np.concatenate([[0], np.cumsum(np.diff(E._t.values) > dt)])
    out = E.groupby(grp).agg(time=('time', 'first'), lat=('lat', 'first'), lon=('lon', 'first'), depth_km=('depth_km', 'first'),
                             n_picks=('n_picks', 'sum'), picks=('picks', ' '.join), day=('day', 'first'), n_merged=('time', 'size'))
    return out.reset_index(drop=True)


def locate_main(kind):
    global _STA, _CORR
    _STA = pd.read_csv(os.path.join(YD, 'stations.csv'))[['net', 'sta', 'lat', 'lon', 'elev_m']].dropna()
    cp = os.path.join(OUT, 'stacorr.csv')
    _CORR = pd.read_csv(cp).set_index('sta')['corr'] if os.path.exists(cp) and os.environ.get('NOCORR') is None else None
    E = []
    for f in sorted(glob.glob(os.path.join(OUT, 'assoc', kind, '*.csv'))):
        e = pd.read_csv(f)
        if len(e):
            E.append(e.assign(day=os.path.basename(f)[:10]))
    if not E:
        print(kind, 'no events', flush=True)
        return
    E = merge_split(pd.concat(E, ignore_index=True))
    with Pool(NPROC) as pool:
        res = pool.map(locate_event, list(enumerate(E.picks)), chunksize=50)
    ev = pd.DataFrame([r[0] for r in res if r])
    pk = pd.concat([r[1] for r in res if r], ignore_index=True)
    ev = E.drop(columns=['picks']).rename(columns={'time': 'gamma_time', 'lat': 'gamma_lat', 'lon': 'gamma_lon'}).reset_index().rename(
        columns={'index': 'j'}).merge(ev, on='j', how='left')
    tag = kind + ('_corr' if _CORR is not None else '')
    os.makedirs(os.path.join(OUT, 'loc'), exist_ok=True)
    ev.to_csv(os.path.join(OUT, 'loc', f'{tag}.csv'), index=False)
    pk.to_csv(os.path.join(OUT, 'loc', f'{tag}_picks.csv'), index=False)
    n = len(ev)
    print(tag, 'events', n, 'located ok', int(ev.ok.fillna(False).sum()), 'median rms', ev.rms[ev.ok.fillna(False)].median(), flush=True)


def stacorr_main():
    ev = pd.read_csv(os.path.join(OUT, 'loc', 'real.csv'))
    pk = pd.read_csv(os.path.join(OUT, 'loc', 'real_picks.csv'))
    good = ev[ev.ok.fillna(False) & (ev.n_sta >= 6) & (ev.rms <= 1.0) & (ev.gap <= 180) & (ev.dist_summit_km <= 15)]
    q = pk[pk.j.isin(good.j)]
    c = q.groupby('sta').res.agg(corr='median', n='size', mad=lambda r: float(np.median(np.abs(r - np.median(r)))))
    c = c[c.n >= 30]
    c.to_csv(os.path.join(OUT, 'stacorr.csv'))
    print(len(good), 'calibration events\n', c.round(2).to_string(), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'stations':
        station_table()
    elif cmd == 'assoc':
        assoc_main(sys.argv[2])
    elif cmd == 'locate':
        locate_main(sys.argv[2])
    elif cmd == 'stacorr':
        stacorr_main()
