"""Run phase associators on the continuous v4 / v3 picks (cont_pick.py), P only, homogeneous
velocity (surface events: apparent speed 1.5-3.5 km/s, section 19).

  pyocto   PyOcto (Münchmeyer 2024), 0D velocity model
  gamma    GaMMA (Zhu et al. 2022), BGMM with DBSCAN pre-clustering
  real     REAL (Zhang et al. 2019), homogeneous velocity grid search, per UTC day

Configs: velocity v (km/s) x pick tolerance tol (s) x minimum picks n. Out, one file per
associator / model / config / group: data/assoc/out/<assoc>/<model>/<cfg>/<group>.csv with
columns time, lat, lon, depth_km, n_picks, picks ("NET.STA@iso_time" ...).

Run in the `assoc` env (pyocto, gamma; REAL binary at ~/tools/REAL/bin/REAL):
    ~/miniconda3/envs/assoc/bin/python scripts/assoc_run.py [pyocto gamma real]
"""
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(REPO, 'data', 'assoc')
REAL_BIN = os.path.expanduser('~/tools/REAL/bin/REAL')
VELS = [1.5, 2.0, 2.5, 3.0]
TOLS = [1.0, 2.0]
NMIN = [4, 5]
CFGS = [dict(v=v, tol=t, n=n) for v, t, n in itertools.product(VELS, TOLS, NMIN)]
cfg_name = lambda c: f'v{c["v"]}_t{c["tol"]}_n{c["n"]}'


def km(lat, lon, lat0, lon0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


def load(group, model):
    p = pd.read_csv(os.path.join(A, 'picks', f'{group}.csv'))
    p = p[p.model == model].copy()
    p['id'] = p.net + '.' + p.sta
    p['ts'] = pd.to_datetime(p.time.str.replace('Z', ''), utc=True)
    p['t'] = p.ts.astype('int64') / 1e9
    st = pd.read_csv(os.path.join(A, 'stations.csv'))
    st['id'] = st.net + '.' + st.sta
    st = st[st.id.isin(p.id.unique())].drop_duplicates('id')
    return p.reset_index(drop=True), st.reset_index(drop=True)


def fmt(rows):
    return pd.DataFrame(rows, columns=['time', 'lat', 'lon', 'depth_km', 'n_picks', 'picks'])


def run_pyocto(p, st, c):
    import pyocto
    lat0, lon0 = st.lat.mean(), st.lon.mean()
    vm = pyocto.VelocityModel0D(p_velocity=c['v'], s_velocity=c['v'] / 1.73, tolerance=c['tol'], association_cutoff_distance=40)
    pad = 0.25
    asc = pyocto.OctoAssociator.from_area(lat=(st.lat.min() - pad, st.lat.max() + pad), lon=(st.lon.min() - pad, st.lon.max() + pad),
                                          zlim=(-4.5, 3.0), velocity_model=vm, time_before=40 / c['v'], n_picks=c['n'],
                                          n_p_picks=c['n'], n_s_picks=0, n_p_and_s_picks=0, pick_match_tolerance=c['tol'],
                                          min_node_size=5.0, min_node_size_location=0.5, min_interevent_time=10.0, n_threads=2)
    stations = pd.DataFrame(dict(id=st.id, latitude=st.lat, longitude=st.lon, elevation=st.elev_m))
    stations = asc.transform_stations(stations)
    picks = pd.DataFrame(dict(station=p.id, time=p.t, phase='P', prob=p.p))
    events, assign = asc.associate(picks, stations)
    if len(events) == 0:
        return fmt([])
    events = asc.transform_events(events)
    rows = []
    for e in events.itertuples():
        a = assign[assign.event_idx == e.idx]
        rows.append(dict(time=pd.Timestamp(e.time, unit='s', tz='UTC').isoformat(), lat=e.latitude, lon=e.longitude, depth_km=e.z,
                         n_picks=len(a), picks=' '.join(f'{s}@{pd.Timestamp(t, unit="s", tz="UTC").isoformat()}' for s, t in zip(a.station, a.time))))
    return fmt(rows)


def run_gamma(p, st, c):
    from gamma.utils import association
    lat0, lon0 = st.lat.mean(), st.lon.mean()
    x, y = km(st.lat, st.lon, lat0, lon0)
    stations = pd.DataFrame({'id': st.id, 'x(km)': x, 'y(km)': y, 'z(km)': -st.elev_m / 1000})
    picks = pd.DataFrame(dict(id=p.id, timestamp=p.ts.dt.tz_localize(None), type='p', prob=p.p, amp=0.0))
    R_ = 45.0
    cfg = {'dims': ['x(km)', 'y(km)', 'z(km)'], 'use_dbscan': True, 'use_amplitude': False,
           'x(km)': (x.min() - R_, x.max() + R_), 'y(km)': (y.min() - R_, y.max() + R_), 'z(km)': (-4.5, 3.0),
           'vel': {'p': c['v'], 's': c['v'] / 1.73}, 'method': 'BGMM', 'oversample_factor': 4,
           'dbscan_eps': 40 / c['v'], 'dbscan_min_samples': 3, 'dbscan_min_cluster_size': 500, 'dbscan_max_time_space_ratio': 10,
           'min_picks_per_eq': c['n'], 'min_p_picks_per_eq': c['n'], 'min_s_picks_per_eq': 0,
           'max_sigma11': c['tol'], 'max_sigma22': 1.0, 'max_sigma12': 1.0, 'ncpu': 1}
    cfg['bfgs_bounds'] = ((cfg['x(km)'][0] - 1, cfg['x(km)'][1] + 1), (cfg['y(km)'][0] - 1, cfg['y(km)'][1] + 1), (-5, 4), (None, None))
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        events, assign = association(picks, stations, cfg, method=cfg['method'])
    if not events:
        return fmt([])
    E = pd.DataFrame(events)
    As = pd.DataFrame(assign, columns=['pick_idx', 'event_idx', 'prob_gamma'])
    rows = []
    for e in E.itertuples():
        a = picks.loc[As[As.event_idx == e.event_index].pick_idx]
        la = lat0 + e[E.columns.get_loc('y(km)') + 1] / 110.57
        lo = lon0 + e[E.columns.get_loc('x(km)') + 1] / (111.32 * np.cos(np.radians(lat0)))
        rows.append(dict(time=pd.Timestamp(e.time).tz_localize('UTC').isoformat(), lat=la, lon=lo, depth_km=e[E.columns.get_loc('z(km)') + 1],
                         n_picks=len(a), picks=' '.join(f'{s}@{pd.Timestamp(t).tz_localize("UTC").isoformat()}' for s, t in zip(a.id, a.timestamp))))
    return fmt(rows)


def run_real(p, st, c):
    rows = []
    lat_c = st.lat.mean()
    for day, q in p.groupby(p.ts.dt.floor('D')):
        tmp = tempfile.mkdtemp(prefix='real_')
        try:
            pdir = os.path.join(tmp, 'pick')
            os.makedirs(pdir)
            t0 = day.timestamp()
            for sid, h in q.groupby('id'):
                with open(os.path.join(pdir, f'{sid}.P.txt'), 'w') as f:
                    for t, pr in zip(h.t, h.p):
                        f.write(f'{t - t0:.3f} {pr:.3f} 0.0\n')
            with open(os.path.join(tmp, 'station.dat'), 'w') as f:
                for s in st.itertuples():
                    f.write(f'{s.lon:.5f} {s.lat:.5f} {s.net} {s.sta} HHZ {s.elev_m / 1000:.3f}\n')
            D = f'{day.year}/{day.month:02d}/{day.day:02d}/{lat_c:.3f}'
            R = '0.2/2/0.02/1/10'
            V = f'{c["v"]}/{c["v"] / 1.73:.3f}/{c["v"]}/{c["v"] / 1.73:.3f}/1'
            S = f'{c["n"]}/0/{c["n"]}/0/{c["tol"]}/0.1/1.5/0/0.5/3'
            subprocess.run([REAL_BIN, f'-D{D}', f'-R{R}', f'-S{S}', f'-V{V}', 'station.dat', 'pick'], cwd=tmp,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3600)
            ph = os.path.join(tmp, 'phase_sel.txt')
            if not os.path.exists(ph):
                continue
            cur = None
            for line in open(ph):
                w = line.split()
                if len(w) >= 14 and w[0].isdigit() and len(w[1]) == 4:          # event line
                    if cur:
                        rows.append(cur)
                    tsec = float(w[5])
                    cur = dict(time=pd.Timestamp(t0 + tsec, unit='s', tz='UTC').isoformat(), lat=float(w[7]), lon=float(w[8]),
                               depth_km=float(w[9]), n_picks=0, picks=[])
                elif cur and len(w) >= 5:
                    cur['picks'].append(f'{w[0]}.{w[1]}@{pd.Timestamp(t0 + float(w[3]), unit="s", tz="UTC").isoformat()}')
                    cur['n_picks'] += 1
            if cur:
                rows.append(cur)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    for r in rows:
        r['picks'] = ' '.join(r['picks'])
    return fmt(rows)


RUN = {'pyocto': run_pyocto, 'gamma': run_gamma, 'real': run_real}


def task(args):
    name, model, c, g = args
    dst = os.path.join(A, 'out', name, model, cfg_name(c), f'{g}.csv')
    p, st = load(g, model)
    try:
        out = RUN[name](p, st, c) if len(p) >= c['n'] else fmt([])
    except Exception as ex:  # noqa: BLE001
        return f'FAIL {name} {model} {cfg_name(c)} {g} {repr(ex)[:200]}'
    out.to_csv(dst, index=False)
    return f'{name} {model} {cfg_name(c)} {g} {len(out)}'


def main():
    from multiprocessing import Pool
    which = sys.argv[1:] or list(RUN)
    G = pd.read_csv(os.path.join(A, 'groups.csv'))
    jobs = []
    for name in which:
        for model in ('a4', 'a3'):
            for c in CFGS:
                d = os.path.join(A, 'out', name, model, cfg_name(c))
                os.makedirs(d, exist_ok=True)
                jobs += [(name, model, c, g) for g in G.group
                         if not os.path.exists(os.path.join(d, f'{g}.csv')) and os.path.exists(os.path.join(A, 'picks', f'{g}.csv'))]
    print(len(jobs), 'jobs', flush=True)
    with Pool(int(os.environ.get('NPROC', 6))) as pool:
        for msg in pool.imap_unordered(task, jobs):
            print(msg, flush=True)


if __name__ == '__main__':
    main()
