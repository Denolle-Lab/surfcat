"""Marine 17 Oct item 5: one summary over the 49 ESEC validation events.

Estimates per event (error = km from the ESEC point):
  a4, a3, analyst        pick locations (section 19, 3d_assoc)
  env_onset, enveloc     envelope onsets with the pick locator; env-loc XCOR
  env_peak, env_centroid, amp_max   the strongest-radiation group (item 2)
  onset_median           median of the onset locations (item 1, esec_combine.py)
  filtered_a4            v4 after residual-based station removal (item 4, esec_robust.py), rule fixed
                         before looking: remove while the worst |residual| > 1.5 s, keeping >= 5
                         stations and an azimuthal gap <= 180 deg
  assoc_a4               v4 picks from continuous data grouped by GaMMA (section 27, its chosen
                         setting), relocated with the section 19 locator
Outputs: error histogram per estimate; how often association / station filtering / the onset
median beat the v4 location (by > 0.5 km); drainage of each estimate vs the ESEC point (HUC-12
relation, same HUC-10 river basin, same glacier), from esec_drainage.py.

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/esec_summary.py
Out: data/esec_loc/summary/{errors,hist,improve,drainage}.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_class_maxerr as C  # noqa: E402
import esec_drainage as DR  # noqa: E402
import esec_locate as L  # noqa: E402
from assoc_eval import ts  # noqa: E402

OUT = L.OUT
DST = os.path.join(OUT, 'summary')
A = os.path.join(L.REPO, 'data', 'assoc')
RULE = '|res| > 1.5 s while >= 5 stations and gap <= 180 deg'
BINS = [0, 1, 2, 3, 5, 10, np.inf]
BLAB = ['< 1', '1-2', '2-3', '3-5', '5-10', '> 10']
EST = ['a4', 'a3', 'analyst', 'env_onset', 'enveloc', 'amp_max', 'env_peak', 'env_centroid', 'onset_median', 'filtered_a4', 'assoc_a4']
BETTER = 0.5


def assoc_locations(ev):
    """GaMMA (v4, section 27's chosen setting) events matched to ESEC, relocated from their picks."""
    S = pd.read_csv(os.path.join(A, 'eval', 'summary.csv'))
    dev = S[(S.split == 'dev') & (S.other_per_day <= 30) & (S.assoc == 'gamma') & (S.model == 'a4')]
    cfg = dev.loc[(dev.esec_recall + dev.su_recall).idxmax(), 'cfg']
    M = pd.read_csv(os.path.join(A, 'eval', 'esec_matches.csv'))
    M = M[(M.assoc == 'gamma') & (M.model == 'a4') & (M.cfg == cfg) & M.found]
    G = pd.read_csv(os.path.join(A, 'groups.csv')).set_index('group')
    sta = pd.read_csv(os.path.join(A, 'stations.csv'))
    rows = []
    for r in M.itertuples():
        if r.eventid not in ev.index:
            continue
        E = pd.read_csv(os.path.join(A, 'out', 'gamma', 'a4', cfg, f'{r.group}.csv'))
        e0 = ev.loc[r.eventid]
        t = ts(E.time)
        t_es = ts([pd.Timestamp(e0.start).isoformat()])[0]
        k = np.where((t >= t_es - 60) & (t <= t_es + 150))[0]
        if not len(k):
            continue
        q = E.iloc[k[np.argmax(E.n_picks.values[k])]]
        p = []
        for tok in str(q.picks).split():
            sid, tt = tok.split('@')
            net, s = sid.split('.')
            p.append(dict(net=net, sta=s, t=ts([tt])[0]))
        p = pd.DataFrame(p).merge(sta, on=['net', 'sta']).drop_duplicates('sta')
        if len(p) < L.MIN_STA:
            continue
        p['t'] -= p.t.min()
        x, y = L.km_xy(p.lat.values, p.lon.values, e0.latitude, e0.longitude)
        p = p.assign(x=x, y=y, z=p.elev_m.values / 1000)
        first = p.sort_values('t').head(4)
        cx, cy = first.x.median(), first.y.median()
        p = p[np.hypot(p.x - cx, p.y - cy) <= L.MAX_DIST]
        if len(p) < L.MIN_STA:
            continue
        ax = np.arange(-25, 25.01, 0.25)
        gx, gy = [a_.ravel() for a_ in np.meshgrid(cx + ax, cy + ax)]
        gz = L.elevation(e0.latitude + gy / 110.57, e0.longitude + gx / (111.32 * np.cos(np.radians(e0.latitude)))) / 1000
        b, st = L.robust(p[['sta', 'x', 'y', 'z', 't']], (gx, gy, gz), L.VELS)
        if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
            continue
        rows.append(dict(eventid=r.eventid, estimate='assoc_a4', err_km=float(np.hypot(b['x'], b['y'])),
                         lat=e0.latitude + b['y'] / 110.57, lon=e0.longitude + b['x'] / (111.32 * np.cos(np.radians(e0.latitude)))))
    return pd.DataFrame(rows), cfg


def main():
    os.makedirs(DST, exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    la = pd.read_csv(os.path.join(OUT, 'diag', 'locations_all.csv'))
    ids = sorted(la.eventid.unique())
    ev = ev.loc[ids]
    ev['cls'] = ev.subtype.map(C.CLASS)
    rows = [la[la.method.isin(EST)].rename(columns={'method': 'estimate'})[['eventid', 'estimate', 'err_km', 'lat', 'lon']]]
    cm = pd.read_csv(os.path.join(OUT, 'combine', 'locations.csv'))
    rows.append(cm[(cm.set == 'onset') & (cm.how == 'median')].assign(estimate='onset_median')[['eventid', 'estimate', 'err_km', 'lat', 'lon']])
    rr = pd.read_csv(os.path.join(OUT, 'robust', 'rules.csv'))
    rows.append(rr[(rr.method == 'a4') & (rr.rule == RULE)].assign(estimate='filtered_a4')[['eventid', 'estimate', 'err_km', 'lat', 'lon']])
    asc, cfg = assoc_locations(ev)
    rows.append(asc)
    Er = pd.concat(rows, ignore_index=True)
    Er = Er[Er.eventid.isin(ids)].merge(ev[['cls']], left_on='eventid', right_index=True)
    Er.to_csv(os.path.join(DST, 'errors.csv'), index=False)

    # histogram + summary per estimate
    H = []
    for est in EST:
        q = Er[Er.estimate == est].err_km
        cnt = np.histogram(q, BINS)[0]
        H.append(dict(estimate=est, n=len(q), median=q.median(), w3=(q <= 3).mean(), far5=int((q > 5).sum()),
                      far10=int((q > 10).sum()), **{f'b{i}': int(c) for i, c in enumerate(cnt)}))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(DST, 'hist.csv'), index=False)

    # how often each alternative beats the v4 location
    base = Er[Er.estimate == 'a4'].set_index('eventid').err_km
    I = []
    for est in ('onset_median', 'filtered_a4', 'assoc_a4', 'enveloc', 'a3'):
        q = Er[Er.estimate == est].set_index('eventid').err_km
        both = base.index.intersection(q.index)
        d = q[both] - base[both]
        I.append(dict(estimate=est, n_paired=len(both), better=int((d < -BETTER).sum()), worse=int((d > BETTER).sum()),
                      same=int((d.abs() <= BETTER).sum()), med_change=float(d.median()) if len(d) else np.nan,
                      far5_base=int((base[both] > 5).sum()), far5=int((q[both] > 5).sum()),
                      only_here=int(len(q.index.difference(base.index)))))
    I = pd.DataFrame(I)
    I.to_csv(os.path.join(DST, 'improve.csv'), index=False)

    # drainage: existing relations for the single methods + the new estimates classified here
    R0 = pd.read_csv(os.path.join(OUT, 'drainage', 'relations.csv')).rename(columns={'kind': 'estimate'})
    new = Er[Er.estimate.isin(['onset_median', 'filtered_a4', 'assoc_a4'])]
    P = pd.concat([pd.DataFrame(dict(eventid=ev.index, kind='esec', lat=ev.latitude.values, lon=ev.longitude.values)),
                   new.rename(columns={'estimate': 'kind'})[['eventid', 'kind', 'lat', 'lon']]], ignore_index=True)
    near = {r.eventid: min(DR.SUMMITS, key=lambda v: np.hypot(r.lat - DR.SUMMITS[v][0], (r.lon - DR.SUMMITS[v][1]) * np.cos(np.radians(r.lat))))
            for r in P[P.kind == 'esec'].itertuples()}
    P['cluster'] = P.eventid.map(near)
    R1 = DR.relate(DR.classify(P)).rename(columns={'kind': 'estimate'})
    R = pd.concat([R0[R0.estimate.isin(EST)], R1], ignore_index=True)
    R.to_csv(os.path.join(DST, 'drainage_rows.csv'), index=False)
    D = []
    for est in EST:
        q = R[R.estimate == est]
        if not len(q):
            continue
        gl = q[q.esec_glacier.notna()]
        D.append(dict(estimate=est, n=len(q), same=(q.relation == 'same').mean(), same_huc10=q.same_huc10.mean(),
                      down=(q.relation.isin(['downstream', 'upstream'])).mean(), other=(q.relation == 'other drainage').mean(),
                      n_glacier=len(gl), same_glacier=gl.same_glacier.mean() if len(gl) else np.nan))
    D = pd.DataFrame(D)
    D.to_csv(os.path.join(DST, 'drainage.csv'), index=False)
    pd.set_option('display.width', 220)
    print('GaMMA cfg', cfg)
    print(H.round(2).to_string())
    print(I.round(2).to_string())
    print(D.round(2).to_string())


if __name__ == '__main__':
    main()
