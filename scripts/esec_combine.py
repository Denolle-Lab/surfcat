"""Marine 17 Oct items 1-2: combine location estimates, by measurement type.

Per event, every method's misfit surface is rebuilt on one common grid, the surfaces are
combined, and the best node of the combination is the combined location. That is compared
with averaging the locations each method already picked.

Onset methods (when the event starts):
  a4, a3, analyst   the picks each method's final location used (picks_used.csv), same 3D
                    locator as esec_locate 3d_assoc
  env_onset         envelope onsets (diag/env_times.csv), cleaned with esec_locate.robust
                    exactly as esec_diag.compare does
  enveloc           env-loc XCOR misfit (combine/xcor/, scripts/esec_xcor_surface.py; min over
                    depth on XCOR's 0.04 deg grid, bilinear onto the common grid, max misfit
                    outside it). XCOR lags track onset differentials (section 23).
Centroid methods (where it radiates most):
  env_peak, env_centroid   envelope peak / energy-centroid times, same locator as env_onset
  amp_max           AmpLoc strongest 6 Hz window: 1 - R^2 of ln A + B r = c + s ln r
                    (esec_amploc_snr.fit, min over AmpLoc depths, AmpLoc's 30 x 30 km
                    summit grid), Rainier events only
Grid: 60 x 60 km, 0.25 km, centred on the median position of every station used by any
method (reference-free); nodes on the DEM surface. Time misfit m_i(node) = mean |residual|
(L1, origin time = median residual), minimised over apparent velocity 1.5-3.5 km/s.
Every surface becomes a likelihood with the same rule: ln P_i = -n_i m_i / min(m_i)
(Laplace with b = best-node misfit for the time methods; the same relative-misfit form for
XCOR and AmpLoc), n_i stations, normalised over the grid.
Combinations:
  sum      argmax sum_i P_i          (mixture: a node is good if ANY method likes it)
  product  argmax prod_i P_i         (joint: a node must suit EVERY method)
  mean     mean of the methods' own locations (km frame)
  median   coordinate-wise median of the methods' own locations
Sets: picks = a4 + env_onset, onset = every onset method, onset_nov3 = onset without a3,
centroid = every centroid method, everything = onset + centroid.

Out: data/esec_loc/combine/{locations,surfaces_meta}.csv, surfaces/<eventid>.npz
"""
import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
CMB = os.path.join(OUT, 'combine')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
import esec_amploc_snr as A  # noqa: E402
import esec_locate as L  # noqa: E402

HALF, STEP = 30.0, 0.25
ONSET = ['a4', 'a3', 'analyst', 'env_onset', 'enveloc']
CENTROID = ['env_peak', 'env_centroid', 'amp_max']
SETS = {'picks': ['a4', 'env_onset'], 'onset': ONSET, 'onset_nov3': [m for m in ONSET if m != 'a3'],
        'centroid': CENTROID, 'everything': ONSET + CENTROID}
ENV_COL = {'env_onset': 't_env_onset', 'env_peak': 't_env_peak', 'env_centroid': 't_env_centroid'}


def stations():
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    sta = pd.concat([sta, sc[~sc.set_index(['net', 'sta']).index.isin(sta.set_index(['net', 'sta']).index)]])
    miss = sta.elev_m.isna()
    sta.loc[miss, 'elev_m'] = L.elevation(sta.lat[miss].values, sta.lon[miss].values)
    return sta.drop_duplicates(['net', 'sta'])


def env_used(et, sta, e, col):
    """Final station set of an envelope-time location (as esec_diag._locate_times)."""
    g = et.merge(sta, on=['net', 'sta']).rename(columns={col: 't'}).dropna(subset=['t']).drop_duplicates('sta')
    if len(g) < L.MIN_STA:
        return None
    x, y = L.km_xy(g.lat.values, g.lon.values, e.latitude, e.longitude)
    g = g.assign(x=x, y=y, z=g.elev_m.values / 1000)
    first = g.sort_values('t').head(4)
    cx, cy = first.x.median(), first.y.median()
    g = g[np.hypot(g.x - cx, g.y - cy) <= L.MAX_DIST]
    if len(g) < L.MIN_STA:
        return None
    ax = np.arange(-25, 25.01, 0.25)
    gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
    gz = L.elevation(e.latitude + gy / 110.57, e.longitude + gx / (111.32 * np.cos(np.radians(e.latitude)))) / 1000
    b, st = L.robust(g[['net', 'sta', 'x', 'y', 'z', 't']], (gx, gy, gz), L.VELS)
    if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
        return None
    return st, (b['x'], b['y'])


def surface(st, gx, gy, gz):
    """min over v of mean |res - median res| per node."""
    d = np.sqrt((gx[:, None] - st.x.values[None]) ** 2 + (gy[:, None] - st.y.values[None]) ** 2
                + (gz[:, None] - st.z.values[None]) ** 2)
    t = st.t.values[None]
    best = np.full(len(gx), np.inf)
    for v in L.VELS:
        r = t - d / v
        r = r - np.median(r, axis=1, keepdims=True)
        best = np.minimum(best, np.mean(np.abs(r), axis=1))
    return best


def xcor_surface(eid, lat0, lon0, gx, gy):
    """env-loc misfit interpolated onto the common grid; (surface, n_sta, own xy) or None."""
    from scipy.interpolate import RegularGridInterpolator
    f = os.path.join(CMB, 'xcor', f'{eid}.npz')
    if not os.path.exists(f):
        return None
    z = np.load(f)
    lats, lons, m = z['lats'], z['lons'], z['misfit']
    glat = lat0 + gy / 110.57
    glon = lon0 + gx / (111.32 * np.cos(np.radians(lat0)))
    it = RegularGridInterpolator((lats, lons), m, bounds_error=False, fill_value=float(m.max()))
    return it(np.c_[glat, glon]), int(z['n_sta']), L.km_xy(float(z['lat']), float(z['lon']), lat0, lon0)


class Amp:
    """AmpLoc strongest-window amplitudes from the isolated DB (amp_method_id 140)."""
    def __init__(self):
        si = pd.read_csv(os.path.join(A.W, 'staInfo_rainier.txt'), sep=r'\s+', comment='#', header=None,
                         names=['nslc', 'lat', 'lon', 'elev'])
        si['sta'] = si.nslc.str.split('.').str[1]
        self.si = si.drop_duplicates('sta').set_index('sta')
        a = pd.read_csv(os.path.join(OUT, 'amploc.csv'))
        a = a[a.freq == A.F]
        self.best = a.loc[a.groupby('eventid').amplitude.idxmax()].set_index('eventid')
        self.con = sqlite3.connect(os.path.join(A.W, 'amp_rainier.db'))

    def stations(self, eid):
        if eid not in self.best.index:
            return None
        a = pd.read_sql('select s.scnl, s.amplitude from loc_to_amp l join station_amp_loc s on s.amp_key = l.amp_key '
                        'where l.event_key = ?', self.con, params=(int(self.best.loc[eid, 'event_key']),))
        a['sta'] = a.scnl.str.split('.').str[0]
        a = a[a.sta.isin(self.si.index)].drop_duplicates('sta')
        s = self.si.loc[a.sta]
        return pd.DataFrame(dict(sta=a.sta.values, lat=s.lat.values, lon=s.lon.values, elev_m=s.elev.values,
                                 lnA=np.log(a.amplitude.values)))

    @staticmethod
    def surface(st, gx, gy, lat0, lon0):
        """1 - R^2 per node, min over depth; misfit 1 outside AmpLoc's own 30 x 30 km summit grid."""
        best = np.full(len(gx), np.inf)
        el = st.elev_m.values / 1000
        for dz in A.DEPS:
            rad = np.sqrt((gx[:, None] - st.x.values[None]) ** 2 + (gy[:, None] - st.y.values[None]) ** 2 + (dz + el[None]) ** 2)
            xx, yy = np.log(rad), st.lnA.values[None] + A.B * rad
            xm, ym = xx.mean(1, keepdims=True), yy.mean(1, keepdims=True)
            sxy, sxx, syy = ((xx - xm) * (yy - ym)).sum(1), ((xx - xm) ** 2).sum(1), ((yy - ym) ** 2).sum(1)
            slope = sxy / sxx
            best = np.minimum(best, np.where((slope < 0) & (slope > -10), 1 - sxy ** 2 / (sxx * syy), 1.0))
        sx, sy = L.km_xy(A.RAINIER[0], A.RAINIER[1], lat0, lon0)
        return np.where((np.abs(gx - sx) <= A.HALF) & (np.abs(gy - sy) <= A.HALF), best, 1.0)


def lnp(m, n):
    a = -n * m / max(m.min(), 1e-3)
    return a - np.logaddexp.reduce(a)


def area90(lp):
    p = np.sort(np.exp(lp))[::-1]
    return float(np.searchsorted(np.cumsum(p), 0.9) + 1) * STEP ** 2


def main(args):
    os.makedirs(os.path.join(CMB, 'surfaces'), exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    sta = stations()
    used = pd.read_csv(os.path.join(OUT, 'picks_used.csv')).merge(sta[['net', 'sta', 'lat', 'lon', 'elev_m']], on=['net', 'sta'])
    loc = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    loc = loc[loc.variant == '3d_assoc'].set_index(['eventid', 'method'])
    et = pd.read_csv(os.path.join(OUT, 'diag', 'env_times.csv'))
    la = pd.read_csv(os.path.join(OUT, 'diag', 'locations_all.csv'))
    amp = Amp()
    ids = args.events or sorted(la.eventid.unique())
    rows, meta = [], []
    for eid in ids:
        e = ev.loc[eid]
        lat0, lon0, cosl = e.latitude, e.longitude, np.cos(np.radians(e.latitude))
        S, own = {}, {}
        for m in ('a4', 'a3', 'analyst'):
            g = used[(used.eventid == eid) & (used.method == m)]
            if len(g) >= L.MIN_STA and (eid, m) in loc.index:
                x, y = L.km_xy(g.lat.values, g.lon.values, lat0, lon0)
                S[m] = g.assign(x=x, y=y, z=g.elev_m.values / 1000)
                q = loc.loc[(eid, m)]
                own[m] = L.km_xy(q.lat, q.lon, lat0, lon0)
        for m, col in ENV_COL.items():
            r = env_used(et[et.eventid == eid], sta, e, col)
            if r is not None:
                S[m], own[m] = r
        a = amp.stations(eid)
        if a is not None and len(a) >= L.MIN_STA:
            x, y = L.km_xy(a.lat.values, a.lon.values, lat0, lon0)
            S['amp_max'] = a.assign(x=x, y=y)
            q = amp.best.loc[eid]
            own['amp_max'] = L.km_xy(q.latitude, q.longitude, lat0, lon0)
        if not S:
            continue
        allst = pd.concat([s[['x', 'y']] for s in S.values()])
        cx, cy = allst.x.median(), allst.y.median()
        ax = np.arange(-HALF, HALF + 1e-9, STEP)
        gx, gy = [a_.ravel() for a_ in np.meshgrid(cx + ax, cy + ax)]
        gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * cosl)) / 1000
        M, N = {}, {}
        for m, s in S.items():
            M[m] = Amp.surface(s, gx, gy, lat0, lon0) if m == 'amp_max' else surface(s, gx, gy, gz)
            N[m] = len(s)
        xs = xcor_surface(eid, lat0, lon0, gx, gy)
        if xs is not None:
            M['enveloc'], N['enveloc'], own['enveloc'] = xs
        LP = {m: lnp(M[m], N[m]) for m in M}
        np.savez_compressed(os.path.join(CMB, 'surfaces', f'{eid}.npz'), cx=cx, cy=cy, half=HALF, step=STEP,
                            **{f'm_{k}': v.astype(np.float32) for k, v in M.items()},
                            **{f'n_{k}': v for k, v in N.items()})

        def add(mset, how, ms, x, y, a90=np.nan):
            rows.append(dict(eventid=eid, set=mset, how=how, methods='+'.join(ms), n_methods=len(ms),
                             x=x, y=y, lat=lat0 + y / 110.57, lon=lon0 + x / (111.32 * cosl),
                             err_km=float(np.hypot(x, y)), area90_km2=a90))

        for m in M:
            i = int(np.argmin(M[m]))
            meta.append(dict(eventid=eid, method=m, n_sta=N[m], min_misfit=float(M[m].min()),
                             grid_vs_own_km=float(np.hypot(gx[i] - own[m][0], gy[i] - own[m][1])),
                             area90_km2=area90(LP[m])))
            add('single', m, [m], *own[m], area90(LP[m]))
        for name, want in SETS.items():
            ms = [m for m in want if m in M]
            if len(ms) < 2 or (name == 'picks' and len(ms) < len(want)):
                continue
            ps = np.logaddexp.reduce([LP[m] for m in ms], axis=0)
            pp = np.sum([LP[m] for m in ms], axis=0)
            pp = pp - np.logaddexp.reduce(pp)
            i, j = int(np.argmax(ps)), int(np.argmax(pp))
            add(name, 'sum', ms, gx[i], gy[i])
            add(name, 'product', ms, gx[j], gy[j], area90(pp))
            xy = np.array([own[m] for m in ms])
            add(name, 'mean', ms, *xy.mean(0))
            add(name, 'median', ms, *np.median(xy, 0))
        print(eid, ' '.join(f'{m}:{N[m]}' for m in M), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(CMB, 'locations.csv'), index=False)
    md = pd.DataFrame(meta)
    md.to_csv(os.path.join(CMB, 'surfaces_meta.csv'), index=False)
    print('grid argmin vs stored location (km):', md.groupby('method').grid_vs_own_km.describe().round(2).to_string(), sep='\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=int, nargs='*')
    main(ap.parse_args())
