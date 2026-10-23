"""Marine 17 Oct item 4: how robust are the pick locations to the stations used?

For v4 and v3 (section 19 locator, variant 3d_assoc, reproduced by esec_class_maxerr.prep / loc3d):

  geometry      per location: stations used and the azimuthal gap seen from the location itself
                (largest angle between neighbouring station azimuths, 0-360 deg; reference-free)
  leave one out every used station dropped in turn and the event relocated: shift from the full
                location, error vs ESEC, stations, gap. Jackknife spread = median / max shift.
  bootstrap     the 200-resample station bootstrap stored by esec_locate (boot_med_km, boot_90_km)
  residual      the station with the largest |residual| removed and the event relocated, again and
  removal       again until fewer than 4 consistent picks are left: error, stations, gap, misfit per
                step, so a removal that leaves a one-sided network shows as a jump in the gap
  rules         reference-free stopping rules on that removal path: remove while the worst |residual|
                exceeds R s, optionally only while >= 5 stations stay and the gap stays <= GAP deg.
                They are judged on these same 49 events: an upper bound on what they would gain.

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/esec_robust.py
Out: data/esec_loc/robust/{events,loo,steps,rules}.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_class_maxerr as C  # noqa: E402
import esec_locate as L  # noqa: E402

OUT = L.OUT
DST = os.path.join(OUT, 'robust')
MODELS = ['a4', 'a3']
RULES = [dict(r=r, n5=n5, gap=gap) for r in (2.0, 1.5, 1.0) for n5, gap in ((False, None), (True, 180.0))]
rule_name = lambda R: f'|res| > {R["r"]:g} s' + (' while >= 5 stations and gap <= 180 deg' if R['n5'] else '')


def gap_deg(st, x0, y0):
    az = np.sort(np.degrees(np.arctan2(st.x.values - x0, st.y.values - y0)) % 360)
    if len(az) < 2:
        return 360.0
    return float(np.max(np.diff(np.r_[az, az[0] + 360])))


def summary(b, st):
    return dict(x=b['x'], y=b['y'], err=float(np.hypot(b['x'], b['y'])), n=len(st), gap=gap_deg(st, b['x'], b['y']),
                misfit=float(b['misfit']), max_res=float(np.abs(st.res).max()))


def main():
    os.makedirs(DST, exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    ev['cls'] = ev.subtype.map(C.CLASS)
    sta = C.stations()
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv')).merge(sta[['net', 'sta', 'lat', 'lon', 'elev_m']], on=['net', 'sta'])
    stored = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    stored = stored[stored.variant == '3d_assoc'].set_index(['eventid', 'method'])
    E, LOO, STEPS, RULE = [], [], [], []
    for (eid, m), g0 in pk[pk.method.isin(MODELS)].groupby(['eventid', 'method']):
        e = ev.loc[eid]
        g, G = C.prep(g0, e)
        r = C.loc3d(g, G)
        if r is None:
            continue
        b, st = r
        base = summary(b, st)
        assert abs(stored.loc[(eid, m), 'err_km'] - base['err']) < 1e-6, (eid, m)
        # leave one station out
        shifts = []
        for s in st.sta:
            ro = C.loc3d(g[g.sta != s], G)
            row = dict(eventid=eid, method=m, sta=s, located=ro is not None)
            if ro:
                q = summary(*ro)
                row.update(err_km=q['err'], shift_km=float(np.hypot(q['x'] - base['x'], q['y'] - base['y'])), n_sta=q['n'],
                           gap=q['gap'], gap_change=q['gap'] - base['gap'])
                shifts.append(row['shift_km'])
            LOO.append(row)
        # residual-based removal path
        removed, cur, path = [], (b, st), []
        while cur is not None:
            q = summary(*cur)
            path.append(dict(eventid=eid, method=m, step=len(removed), removed=' '.join(removed), err_km=q['err'],
                             n_sta=q['n'], gap=q['gap'], misfit=q['misfit'], max_res=q['max_res'],
                             lat=e.latitude + q['y'] / 110.57, lon=e.longitude + q['x'] / (111.32 * np.cos(np.radians(e.latitude)))))
            worst = cur[1].iloc[int(np.argmax(np.abs(cur[1].res.values)))]
            removed.append(worst.sta)
            cur = C.loc3d(g[~g.sta.isin(removed)], G)
        STEPS += path
        # stopping rules on the path (reference-free: residual, station count, gap)
        for R in RULES:
            k = 0
            while k + 1 < len(path) and path[k]['max_res'] > R['r']:
                nxt = path[k + 1]
                if R['n5'] and (nxt['n_sta'] < 5 or nxt['gap'] > R['gap']):
                    break
                k += 1
            RULE.append(dict(eventid=eid, method=m, cls=e.cls, rule=rule_name(R), removed=k, err_km=path[k]['err_km'],
                             n_sta=path[k]['n_sta'], gap=path[k]['gap'], base_err=base['err'], lat=path[k]['lat'], lon=path[k]['lon']))
        sr = stored.loc[(eid, m)]
        E.append(dict(eventid=eid, method=m, name=e['name'], cls=e.cls, err_km=base['err'], n_sta=base['n'], gap=base['gap'],
                      max_res=base['max_res'], loo_med_shift=float(np.median(shifts)) if shifts else np.nan,
                      loo_max_shift=float(np.max(shifts)) if shifts else np.nan,
                      loo_unlocated=int(sum(not z['located'] for z in LOO if z['eventid'] == eid and z['method'] == m)),
                      boot_med_km=sr.boot_med_km, boot_90_km=sr.boot_90_km,
                      best_step_err=min(p['err_km'] for p in path), n_steps=len(path) - 1))
        print(eid, m, f"err {base['err']:.2f} n {base['n']} gap {base['gap']:.0f} loo_max {E[-1]['loo_max_shift']:.2f} steps {len(path) - 1}", flush=True)
    E, LOO, STEPS, RULE = map(pd.DataFrame, (E, LOO, STEPS, RULE))
    for name, df in (('events', E), ('loo', LOO), ('steps', STEPS), ('rules', RULE)):
        df.to_csv(os.path.join(DST, f'{name}.csv'), index=False)
    pd.set_option('display.width', 220)
    for m in MODELS:
        q = E[E.method == m]
        print(m, len(q), 'events; median err', round(q.err_km.median(), 2), 'gap', round(q.gap.median()), 'loo max shift', round(q.loo_max_shift.median(), 2))
    print(RULE.groupby(['method', 'rule']).apply(lambda d: pd.Series(dict(
        med=d.err_km.median(), base_med=d.base_err.median(), far=(d.err_km > 5).sum(), base_far=(d.base_err > 5).sum(),
        better=((d.base_err - d.err_km) > 0.5).sum(), worse=((d.err_km - d.base_err) > 0.5).sum(), removed=d.removed.mean()))).round(2).to_string())


if __name__ == '__main__':
    main()
