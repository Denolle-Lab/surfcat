"""Score every associator / model / config on the continuous-data groups (section 27).

Matching (all times UTC):
  ESEC event   an associated origin in [ESEC start - 60 s, start + 150 s] (the section 19 pick
               search window); if several, the one with most picks. Its location error is
               measured twice: as the associator located it, and relocated with the section 19
               locator (3D grid, free velocity, 3 s residual cut) from the picks it associated,
               so association can be compared without the locators' differences.
  PNSN su      origin in [first su pick - 25 s, first su pick + 5 s]; recall over su events with
               >= 4 picked group stations (and over all).
  earthquake   origin in [predicted first arrival - 15 s, + 60 s] (+ 900 s for M >= 5.5 beyond
               1000 km) of a ComCat earthquake (assoc_truth.py).
  other        everything else: false events or su events missing from the catalogs.
Split: groups g00, g02, ... = dev (choose the config), g01, g03, ... = test (report).

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/assoc_eval.py
Out: data/assoc/eval/{summary,esec_matches}.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402

A = os.path.join(L.REPO, 'data', 'assoc')
DST = os.path.join(A, 'eval')


def ts(s):
    return pd.to_datetime(pd.Series(s).astype(str).str.replace('Z', '', regex=False), utc=True, format='mixed').astype('int64').values / 1e9


def relocate(picks, lat0, lon0, sta):
    """Section 19 locator on one event's associated picks ("NET.STA@time" ...); (lat, lon) or None."""
    rows = []
    for tok in str(picks).split():
        sid, t = tok.split('@')
        net, s = sid.split('.')
        rows.append(dict(net=net, sta=s, t=ts([t])[0]))
    if not rows:
        return None
    p = pd.DataFrame(rows).merge(sta, on=['net', 'sta']).drop_duplicates('sta')
    if len(p) < L.MIN_STA:
        return None
    p['t'] -= p.t.min()
    x, y = L.km_xy(p.lat.values, p.lon.values, lat0, lon0)
    p = p.assign(x=x, y=y, z=p.elev_m.values / 1000)
    first = p.sort_values('t').head(4)
    cx, cy = first.x.median(), first.y.median()
    p = p[np.hypot(p.x - cx, p.y - cy) <= L.MAX_DIST]
    if len(p) < L.MIN_STA:
        return None
    ax = np.arange(-25, 25.01, 0.25)
    gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
    gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))) / 1000
    b, st = L.robust(p[['sta', 'x', 'y', 'z', 't']], (gx, gy, gz), L.VELS)
    if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
        return None
    return float(np.hypot(b['x'], b['y']))


def truth():
    """ESEC, PNSN su and ComCat earthquake tables (assoc_truth.py) with times in s."""
    es = pd.read_csv(os.path.join(A, 'esec.csv'))
    es['t'] = ts(es.time)
    su = pd.read_csv(os.path.join(A, 'su.csv'))
    su['t'] = ts(su.time)
    eq = pd.read_csv(os.path.join(A, 'eq.csv'))
    eq['tp'] = ts(eq.t_p)
    eq['after'] = np.where((eq.mag >= 5.5) & (eq.dist_km > 1000), 900, 60)
    return es, su, eq


def classify(t, group, eq, su, es):
    """Kind of each associated origin time t (s) in one group: esec > su > eq > other (later rules
    overwrite earlier ones), and (>= 4 stations, found) for each PNSN su event."""
    kind = np.full(len(t), 'other', dtype=object)
    for r in eq[eq.group == group].itertuples():
        kind[(t >= r.tp - 15) & (t <= r.tp + r.after)] = 'eq'
    hit_su = []
    for r in su[su.group == group].itertuples():
        k = (t >= r.t - 25) & (t <= r.t + 5)
        kind[k] = 'su'
        hit_su.append((r.n_sta >= 4, bool(k.any())))
    for r in es[es.group == group].itertuples():
        kind[(t >= r.t - 60) & (t <= r.t + 150)] = 'esec'
    return kind, hit_su


def main():
    os.makedirs(DST, exist_ok=True)
    G = pd.read_csv(os.path.join(A, 'groups.csv'))
    G['split'] = ['dev' if int(g[1:]) % 2 == 0 else 'test' for g in G.group]
    done = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(A, 'picks', '*.csv'))}
    G = G[G.group.isin(done)]
    es, su, eq = truth()
    sta = pd.read_csv(os.path.join(A, 'stations.csv'))
    S, M = [], []
    for d in sorted(glob.glob(os.path.join(A, 'out', '*', '*', '*'))):
        assoc, model, cfg = d.split(os.sep)[-3:]
        have = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, '*.csv'))}
        if not set(G.group) <= have:
            print('incomplete', assoc, model, cfg, len(have & set(G.group)), '/', len(G), flush=True)
            continue
        per = {}
        for g in G.itertuples():
            E = pd.read_csv(os.path.join(d, f'{g.group}.csv'))
            E['t'] = ts(E.time) if len(E) else []
            kind, hit_su = classify(E.t.values, g.group, eq, su, es)
            e_ = es[es.group == g.group]
            for r in e_.itertuples():
                k = np.where((E.t.values >= r.t - 60) & (E.t.values <= r.t + 150))[0]
                row = dict(assoc=assoc, model=model, cfg=cfg, split=g.split, group=g.group, eventid=r.eventid, cls=r.cls, found=len(k) > 0)
                if len(k):
                    j = k[np.argmax(E.n_picks.values[k])]
                    e = E.iloc[j]
                    row.update(n_picks=int(e.n_picks), err_own=float(np.hypot((e.lat - r.lat) * 110.57, (e.lon - r.lon) * 111.32 * np.cos(np.radians(r.lat)))),
                               err_reloc=relocate(e.picks, r.lat, r.lon, sta), dt=float(e.t - r.t))
                M.append(row)
            sp = per.setdefault(g.split, dict(hours=0, n=0, eq=0, su=0, esec=0, other=0, su4=0, su4_hit=0, su_all=0, su_hit=0))
            sp['hours'] += g.hours
            sp['n'] += len(E)
            for k_ in ('eq', 'su', 'esec', 'other'):
                sp[k_] += int((kind == k_).sum())
            sp['su4'] += sum(a for a, _ in hit_su)
            sp['su4_hit'] += sum(a and b for a, b in hit_su)
            sp['su_all'] += len(hit_su)
            sp['su_hit'] += sum(b for _, b in hit_su)
        for split, sp in per.items():
            S.append(dict(assoc=assoc, model=model, cfg=cfg, split=split, days=sp['hours'] / 24, events_per_day=sp['n'] / (sp['hours'] / 24),
                          other_per_day=sp['other'] / (sp['hours'] / 24), eq_per_day=sp['eq'] / (sp['hours'] / 24),
                          su4_recall=sp['su4_hit'] / sp['su4'] if sp['su4'] else np.nan, su4_n=sp['su4'],
                          su_recall=sp['su_hit'] / sp['su_all'] if sp['su_all'] else np.nan, su_n=sp['su_all']))
        print(assoc, model, cfg, flush=True)
    M = pd.DataFrame(M)
    S = pd.DataFrame(S)
    r = M.groupby(['assoc', 'model', 'cfg', 'split']).agg(esec_n=('found', 'size'), esec_recall=('found', 'mean'),
                                                         err_own_med=('err_own', 'median'), err_reloc_med=('err_reloc', 'median'),
                                                         n_reloc=('err_reloc', 'count')).reset_index()
    S = S.merge(r, on=['assoc', 'model', 'cfg', 'split'], how='left')
    S.to_csv(os.path.join(DST, 'summary.csv'), index=False)
    M.to_csv(os.path.join(DST, 'esec_matches.csv'), index=False)
    print(S.round(3).to_string())


if __name__ == '__main__':
    main()
