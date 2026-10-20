"""Two simple associators built on the section 19 pick locator, for comparison with PyOcto /
GaMMA / REAL on the continuous picks (section 27).

  window  every unused pick opens a window [t - 2 s, t + 15 s]; if >= n stations picked in it,
          locate with esec_locate.associate (3D grid, free apparent velocity 1.5-3.5 km/s,
          best-P start, drop picks with |res| > 3 s); keep if >= n consistent picks.
  ransac  same windows, but RANSAC: 150 random 4-station subsets (one candidate pick per
          station, drawn by probability) on a 1 km grid; the solution with the most stations
          within tol s wins, then relocated on its inliers with the 0.5 km grid.

Configs: tol (s, RANSAC inlier tolerance; window uses the locator's 3 s) x minimum stations n.
Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/assoc_ours.py [window ransac]
Out: data/assoc/out/<window|ransac>/<model>/t<tol>_n<n>/<group>.csv (same columns as assoc_run.py)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402

A = os.path.join(L.REPO, 'data', 'assoc')
W_BEFORE, W_AFTER = 2.0, 15.0
CFGS = [dict(tol=t, n=n) for t in (1.0, 2.0) for n in (4, 5)]
rng = np.random.default_rng(0)
N_ITER = 150


def grid(st, cx, cy, step, half=25.0):
    ax = np.arange(-half, half + 1e-6, step)
    gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
    gz = L.elevation(st['lat0'] + gy / 110.57, st['lon0'] + gx / (111.32 * np.cos(np.radians(st['lat0'])))) / 1000
    return gx, gy, gz


def load(group, model):
    p = pd.read_csv(os.path.join(A, 'picks', f'{group}.csv'))
    p = p[p.model == model].copy()
    st = pd.read_csv(os.path.join(A, 'stations.csv'))
    p = p.merge(st, on=['net', 'sta'])
    p['id'] = p.net + '.' + p.sta
    p['ts'] = pd.to_datetime(p.time.str.replace('Z', ''), utc=True)
    p['t'] = p.ts.astype('int64') / 1e9
    lat0, lon0 = st.lat.mean(), st.lon.mean()
    x, y = L.km_xy(p.lat.values, p.lon.values, lat0, lon0)
    p = p.assign(x=x, y=y, z=p.elev_m.values / 1000).sort_values('t').reset_index(drop=True)
    return p, dict(lat0=lat0, lon0=lon0)


def solve_window(c, frame, how, tol, n):
    """c: candidate picks in the window (cols id, x, y, z, t, p). Returns (b, st) or None."""
    first = c.sort_values('t').drop_duplicates('id').head(4)
    cx, cy = first.x.median(), first.y.median()
    c = c[np.hypot(c.x - cx, c.y - cy) <= L.MAX_DIST]
    if c.id.nunique() < n:
        return None
    c = c.assign(sta=c.id)
    if how == 'window':
        bp = c.loc[c.groupby('id').p.idxmax()].index
        c = c.assign(best=c.index.isin(bp))
        G = grid(frame, cx, cy, 0.5)
        b, st = L.associate(c[['sta', 'x', 'y', 'z', 't', 'best']], G, L.VELS)
        if len(st) < n or np.abs(st.res).max() > L.MAX_RES:
            return None
        return b, st
    Gc = grid(frame, cx, cy, 1.0)
    c = c.reset_index(drop=True)
    ids, inv = np.unique(c.id.values, return_inverse=True)
    X, Y, Z, T, P = (c[k].values for k in ('x', 'y', 'z', 't', 'p'))
    gx, gy, gz = Gc
    D = np.sqrt((gx[:, None] - X[None]) ** 2 + (gy[:, None] - Y[None]) ** 2 + (gz[:, None] - Z[None]) ** 2)   # (nodes, picks)
    vels = L.VELS[::2]
    best = None
    for _ in range(N_ITER):
        s4 = rng.choice(len(ids), 4, replace=False)
        k = []
        for s_ in s4:
            cand = np.where(inv == s_)[0]
            k.append(cand[0] if len(cand) == 1 else rng.choice(cand, p=P[cand] / P[cand].sum()))
        k = np.array(k)
        bm = (np.inf,)
        for v in vels:
            r = T[k][None] - D[:, k] / v
            t0 = np.median(r, axis=1)
            mis = np.mean(np.abs(r - t0[:, None]), axis=1)
            a = int(np.argmin(mis))
            if mis[a] < bm[0]:
                bm = (mis[a], a, v, t0[a])
        _, a, v, t0 = bm
        dev = np.abs(T - (t0 + D[a] / v))
        ok = dev <= tol
        sta_ok = np.unique(inv[ok])
        key = (len(sta_ok), -dev[ok].mean() if ok.any() else 0)
        if best is None or key > best[0]:
            best = (key, dev)
    dev = best[1]
    inl = c.assign(dev=dev)[dev <= tol].sort_values('dev').drop_duplicates('id')
    if len(inl) < n:
        return None
    G = grid(frame, inl.x.median(), inl.y.median(), 0.5)
    b, st = L.robust(inl[['sta', 'x', 'y', 'z', 't']], G, L.VELS)
    if len(st) < n or np.abs(st.res).max() > tol:
        return None
    return b, st


def run(p, frame, how, tol, n):
    used = np.zeros(len(p), bool)
    rows, i = [], 0
    t = p.t.values
    while i < len(p):
        if used[i]:
            i += 1
            continue
        lo, hi = np.searchsorted(t, t[i] - W_BEFORE), np.searchsorted(t, t[i] + W_AFTER)
        idx = [k for k in range(lo, hi) if not used[k]]
        c = p.loc[idx]
        if c.id.nunique() >= n:
            r = solve_window(c, frame, how, tol, n)
            if r is not None:
                b, st = r
                ot = b['t0']
                if not rows or abs(ot - rows[-1]['_t']) > 10:
                    key = set(zip(st.sta, np.round(st.t, 3)))
                    for k in idx:
                        if (p.id[k], round(p.t[k], 3)) in key:
                            used[k] = True
                    rows.append(dict(_t=ot, time=pd.Timestamp(ot, unit='s', tz='UTC').isoformat(),
                                     lat=frame['lat0'] + b['y'] / 110.57, lon=frame['lon0'] + b['x'] / (111.32 * np.cos(np.radians(frame['lat0']))),
                                     depth_km=-b['z'], n_picks=len(st),
                                     picks=' '.join(f'{s}@{pd.Timestamp(tt, unit="s", tz="UTC").isoformat()}' for s, tt in zip(st.sta, st.t))))
        i += 1
    return pd.DataFrame(rows, columns=['_t', 'time', 'lat', 'lon', 'depth_km', 'n_picks', 'picks']).drop(columns='_t')


def task(args):
    how, model, c, g = args
    dst = os.path.join(A, 'out', how, model, f't{c["tol"]}_n{c["n"]}', f'{g}.csv')
    p, frame = load(g, model)
    out = run(p, frame, how, c['tol'], c['n'])
    out.to_csv(dst, index=False)
    return f'{how} {model} {c} {g} {len(out)}'


def main():
    from multiprocessing import Pool
    which = sys.argv[1:] or ['window', 'ransac']
    G = pd.read_csv(os.path.join(A, 'groups.csv'))
    jobs = []
    for how in which:
        for model in ('a4', 'a3'):
            for c in CFGS:
                if how == 'window' and c['tol'] != 1.0:
                    continue                              # window ignores tol; run once per n
                d = os.path.join(A, 'out', how, model, f't{c["tol"]}_n{c["n"]}')
                os.makedirs(d, exist_ok=True)
                jobs += [(how, model, c, g) for g in G.group
                         if not os.path.exists(os.path.join(d, f'{g}.csv')) and os.path.exists(os.path.join(A, 'picks', f'{g}.csv'))]
    print(len(jobs), 'jobs', flush=True)
    with Pool(int(os.environ.get('NPROC', 16))) as pool:
        for msg in pool.imap_unordered(task, jobs):
            print(msg, flush=True)


if __name__ == '__main__':
    main()
