"""v4 / v3 pick locations by event class, and what drives the largest errors once floods are left out.

1. class table: ESEC subtype -> falls / rock-ice avalanches / snow avalanches / floods. Per class and
   model: events with waveforms at >= 4 stations, events located, median / p75 / max error vs ESEC.
2. worst non-flood events: per station, the pick's residual if the source were at the ESEC point
   (best v and origin time fitted there), the pick probability, envelope peak/noise and distance.
   'Bad' picks = |residual at ESEC| > 1.5 s. Relocating without them shows whether those picks
   alone make the error. Leave-one-station-out shows how much one station moves the location.
3. rules that need no reference (so they could run on new events), applied to every non-flood
   event: envelope SNR gate, pick-probability gate, leave-one-out misfit drop, velocity floor.
   They are judged on these same events, so treat the gains as an upper bound.

Reproduces esec_locate.py locate (variant 3d_assoc) exactly for the baseline (checked below).
Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/esec_class_maxerr.py
Out: data/esec_loc/class_maxerr/{classes,events,stations,loo,rules}.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402

OUT = L.OUT
DST = os.path.join(OUT, 'class_maxerr')
CLASS = {'Rock/debris falls': 'falls', 'Rock/ice/debris avalanches and slides': 'rock/ice avalanches',
         'Snow avalanches': 'snow avalanches', 'Lahar/debris flow/outburst flood': 'debris flows / floods'}
ORDER = ['falls', 'rock/ice avalanches', 'snow avalanches', 'debris flows / floods']
MODELS = ['a4', 'a3']
BAD_RES = 1.5
AX = np.arange(-25, 25.01, 0.25)


def stations():
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    sc = pd.read_csv(os.path.join(L.REPO, 'data/qc/station_coords.csv'))
    sta = pd.concat([sta, sc[~sc.set_index(['net', 'sta']).index.isin(sta.set_index(['net', 'sta']).index)]])
    miss = sta.elev_m.isna()
    sta.loc[miss, 'elev_m'] = L.elevation(sta.lat[miss].values, sta.lon[miss].values)
    return sta


def prep(g, e):
    """Candidate picks in the event km frame, cut to MAX_DIST of the early stations, with the grid."""
    lat0, lon0 = e.latitude, e.longitude
    x, y = L.km_xy(g.lat.values, g.lon.values, lat0, lon0)
    g = g.assign(x=x, y=y, z=g.elev_m.values / 1000, t=g.t_rel.values)
    first = g[g.best].sort_values('t').head(4)
    if first.empty:
        return None, None
    cx, cy = first.x.median(), first.y.median()
    g = g[np.hypot(g.x - cx, g.y - cy) <= L.MAX_DIST]
    gx, gy = [a.ravel() for a in np.meshgrid(cx + AX, cy + AX)]
    gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))) / 1000
    return g, (gx, gy, gz)


def loc3d(g, G, vels=L.VELS):
    """3d_assoc location; None if fewer than MIN_STA consistent picks."""
    if g is None or g.sta.nunique() < L.MIN_STA or not g.best.any():
        return None
    b, st = L.associate(g, G, vels)
    if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
        return None
    return b, st


def main():
    os.makedirs(DST, exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    ev['cls'] = ev.subtype.map(CLASS)
    sta = stations()
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv')).merge(sta[['net', 'sta', 'lat', 'lon', 'elev_m']], on=['net', 'sta'])
    env = pd.read_csv(os.path.join(OUT, 'diag', 'env_times.csv'))[['eventid', 'net', 'sta', 'peak_over_noise']]
    pk = pk.merge(env, on=['eventid', 'net', 'sta'], how='left')
    stored = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    stored = stored[stored.variant == '3d_assoc'].set_index(['eventid', 'method'])
    wa = pd.read_csv(os.path.join(OUT, 'waveform_audit.csv'))
    have = wa[wa.returned & wa.has_z].groupby('eventid').sta.nunique()
    with_data = set(have[have >= L.MIN_STA].index)

    # ---- baseline + per-event diagnostics ----------------------------------------------------
    E, S, LOO, RULE = [], [], [], []
    rules = {
        'baseline': dict(),
        'env SNR >= 2': dict(snr=2.0),
        'env SNR >= 3': dict(snr=3.0),
        'pick p >= 2x threshold': dict(pmul=2.0),
        'leave-one-out misfit drop': dict(loo=True),
        'v >= 2.0 km/s': dict(vmin=2.0),
        'env SNR >= 2 + v >= 2.0': dict(snr=2.0, vmin=2.0),
        'env SNR >= 2 + LOO drop': dict(snr=2.0, loo=True),
        'merge co-located stations': dict(merge=True),
        'influence drop (one station moves it > 5 km)': dict(infl=True),
        'merge + influence drop': dict(merge=True, infl=True),
    }
    THR = {'a4': 0.25, 'a3': 0.063}
    for (eid, m), g0 in pk[pk.method.isin(MODELS)].groupby(['eventid', 'method']):
        e = ev.loc[eid]
        g, G = prep(g0, e)
        if g is None:
            continue
        r = loc3d(g, G)
        if r is None:
            continue
        b, st = r
        err = float(np.hypot(b['x'], b['y']))
        if (eid, m) in stored.index:
            assert abs(stored.loc[(eid, m), 'err_km'] - err) < 1e-6, (eid, m, err, stored.loc[(eid, m), 'err_km'])
        # residuals with the source at the ESEC point: fit v and t0 there (L1, same velocity range)
        z0 = float(L.elevation(np.array([e.latitude]), np.array([e.longitude]))[0]) / 1000
        d0 = np.sqrt(st.x ** 2 + st.y ** 2 + (st.z - z0) ** 2).values
        best = None
        for v in L.VELS:
            rr = st.t.values - d0 / v
            t0 = np.median(rr)
            mis = np.mean(np.abs(rr - t0))
            if best is None or mis < best[0]:
                best = (mis, v, t0)
        res0 = st.t.values - d0 / best[1] - best[2]
        sub = st.assign(res_esec=res0, dist_esec=d0)
        meta = g.drop_duplicates(['sta', 't'])[['sta', 't', 'p', 'peak_over_noise', 'net']]
        sub = sub.merge(meta, on=['sta', 't'], how='left', suffixes=('', '_m'))
        bad = sub[np.abs(sub.res_esec) > BAD_RES]
        # relocate without the bad picks (needs the reference: a diagnostic, not a rule)
        keep = g[~g.set_index(['sta', 't']).index.isin(bad.set_index(['sta', 't']).index) & ~g.sta.isin(bad.sta)]
        rb = loc3d(keep, G)
        err_nobad = float(np.hypot(rb[0]['x'], rb[0]['y'])) if rb else np.nan
        E.append(dict(eventid=eid, method=m, name=e['name'], type=e['type'], cls=e.cls, err_km=err, n_sta=len(st),
                      n_sta_picked=g.sta.nunique(), v=b['v'], v_on_floor=b['v'] <= L.VELS.min() + 1e-9,
                      v_on_ceiling=b['v'] >= L.VELS.max() - 1e-9, misfit=b['misfit'], misfit_esec=best[0],
                      v_esec=best[1], n_bad=len(bad), bad_sta=' '.join(bad.sta), err_without_bad=err_nobad,
                      med_p=float(sub.p.median()), med_snr=float(sub.peak_over_noise.median()),
                      loo_max_shift=np.nan))
        for q in sub.itertuples():
            S.append(dict(eventid=eid, method=m, net=q.net, sta=q.sta, t=q.t, res=q.res, res_esec=q.res_esec,
                          dist_esec_km=q.dist_esec, p=q.p, snr=q.peak_over_noise, bad=abs(q.res_esec) > BAD_RES))
        # leave one station out
        for s in st.sta:
            ro = loc3d(g[g.sta != s], G)
            LOO.append(dict(eventid=eid, method=m, sta=s, err_km=float(np.hypot(ro[0]['x'], ro[0]['y'])) if ro else np.nan,
                            misfit=ro[0]['misfit'] if ro else np.nan, shift_km=float(np.hypot(ro[0]['x'] - b['x'], ro[0]['y'] - b['y'])) if ro else np.nan))
        E[-1]['loo_max_shift'] = max([z['shift_km'] for z in LOO if z['eventid'] == eid and z['method'] == m and np.isfinite(z['shift_km'])], default=np.nan)
        # reference-free rules
        for name, R in rules.items():
            h = g
            if 'snr' in R:
                h = h[~(h.peak_over_noise < R['snr'])]           # keep stations without an envelope value
            if 'pmul' in R:
                h = h[h.p >= R['pmul'] * THR[m]]
            if R.get('merge'):                                   # same site, two names: keep the higher-p one
                site = (h.lat.round(3).astype(str) + h.lon.round(3).astype(str))
                top_sta = h.assign(site=site).sort_values('p', ascending=False).drop_duplicates('site').sta
                h = h[h.sta.isin(set(top_sta))]
            vels = L.VELS[L.VELS >= R.get('vmin', 0) - 1e-9]
            rr = loc3d(h, G, vels)
            if rr and R.get('infl'):
                bb, ss = rr
                sh = []
                for s_ in ss.sta:
                    ro = loc3d(h[h.sta != s_], G, vels)
                    sh.append((np.hypot(ro[0]['x'] - bb['x'], ro[0]['y'] - bb['y']) if ro else np.nan, s_, ro))
                d = np.array([z[0] for z in sh])
                k = int(np.nanargmax(d)) if np.isfinite(d).any() else None
                if k is not None and d[k] > 5 and np.nanmedian(np.delete(d, k)) < 2:
                    rr = sh[k][2]
            if rr and R.get('loo'):
                bb, ss = rr
                trial = []
                for s in ss.sta:
                    ro = loc3d(h[h.sta != s], G, vels)
                    if ro:
                        trial.append((ro[0]['misfit'], s, ro))
                if trial:
                    mis, s, ro = min(trial, key=lambda z: z[0])
                    if mis < 0.6 * bb['misfit']:                  # one station carries > 40% of the misfit
                        rr = ro
            RULE.append(dict(eventid=eid, method=m, cls=e.cls, rule=name,
                             err_km=float(np.hypot(rr[0]['x'], rr[0]['y'])) if rr else np.nan, n_sta=len(rr[1]) if rr else 0))
        print(eid, m, round(err, 2), 'bad', len(bad), round(err_nobad, 2) if rb else None, flush=True)

    E, S, LOO, RULE = map(pd.DataFrame, (E, S, LOO, RULE))
    for name, df in (('events', E), ('stations', S), ('loo', LOO), ('rules', RULE)):
        df.to_csv(os.path.join(DST, f'{name}.csv'), index=False)

    # ---- class table -----------------------------------------------------------------------
    rows = []
    for c in ORDER:
        ids = ev.index[ev.cls == c]
        nd = len(set(ids) & with_data)
        for m in MODELS:
            q = E[(E.method == m) & (E.cls == c)].err_km
            rows.append(dict(cls=c, method=m, n_esec=len(ids), n_data=nd, n_loc=len(q), med=q.median(), p75=q.quantile(.75),
                             max=q.max(), w3=(q <= 3).mean() if len(q) else np.nan, w5=(q <= 5).mean() if len(q) else np.nan))
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(DST, 'classes.csv'), index=False)
    print(C.round(2).to_string())
    nf = E[E.cls != 'debris flows / floods']
    print(nf.sort_values('err_km', ascending=False).head(12)[['eventid', 'method', 'name', 'err_km', 'n_sta', 'v', 'n_bad', 'bad_sta', 'err_without_bad', 'med_snr']].round(2).to_string())
    R = RULE[RULE.cls != 'debris flows / floods']
    print(R.groupby(['method', 'rule']).err_km.agg(['count', 'median', lambda x: x.quantile(.9), 'max']).round(2).to_string())


if __name__ == '__main__':
    main()
