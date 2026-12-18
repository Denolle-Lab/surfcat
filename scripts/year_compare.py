"""Compare our year catalog (year_assoc.py) with the QuakeXNet Rainier catalog, without labels.

  QXCAT      which QuakeXNet catalog: v1 = master_catalog.parquet (start-keyed association, majority vote);
             v2nomerge / v2 = pnw_seismic_event_detection/data/catalog_v2{_nomerge}/events.csv (GPU rerun
             detections, peak-keyed association [+ merge/energy rule for v2], snr-weighted label, score).
  match      QX time falls in [t0 + LO, t0 + HI) of our origin t0. The window comes from the histogram of
             (QX time - our origin). v1 (rounded_start): background ~440 per 10 s, excess -90..0 s (peak
             -60..-40 s, QX windows start before the shaking). v2 (median detection peak): background ~550
             per 10 s, excess 0..+40 s (peak +20..+30 s). The same match on the null catalogs gives the
             chance rate.
  why missed for every QX event we did not match: how many distinct QX stations have one of our
             per-station picks in [t + PW0, t + PW1) -> >= 4 means the picker saw it and the
             associator did not build an event ("assoc reject"), fewer means "picker miss".
  grades     per QX event: A = matched by one of our located events with >= 6 stations, rms <= 1 s,
             gap <= 180 deg; B = matched by any of our events, or >= 4 stations with our picks;
             C = no support from us.

    YEAR=2022 ~/miniconda3/envs/surface/bin/python scripts/year_compare.py
    QXCAT=v2nomerge YEAR=2022 ~/miniconda3/envs/surface/bin/python scripts/year_compare.py
Out: data/year/<YEAR>/compare[_<QXCAT>]/{qx_graded.csv,ours_matched.csv,summary.txt} (no suffix for v1)
"""
import glob
import json
import os

import numpy as np
import pandas as pd

YEAR = int(os.environ.get('YEAR', 2022))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'year', str(YEAR))
QXCAT = os.environ.get('QXCAT', 'v1')
QXDATA = os.path.expanduser('~/pnw_seismic_event_detection/data')
LO, HI = {'v1': (-90.0, 0.0)}.get(QXCAT, (0.0, 40.0))
# our picks counted in [t + PW0, t + PW1): v1 start precedes the shaking, v2 peak follows the P onset
PW0, PW1 = (0.0, 150.0) if QXCAT == 'v1' else (-60.0, 30.0)
CMP = os.path.join(OUT, 'compare' + ('' if QXCAT == 'v1' else '_' + QXCAT))
PEAK = -50.0 if QXCAT == 'v1' else 25.0
NULLS = ['null1', 'null2', 'null3', 'null4', 'null5']


def load_qx():
    if QXCAT == 'v1':
        q = pd.read_parquet(os.path.join(QXDATA, 'master_catalog.parquet'))
        q = q[q.year == YEAR].reset_index(drop=True)
        q['t'] = pd.to_datetime(q.rounded_start, utc=True).astype('int64') / 1e9
    else:
        q = pd.read_csv(os.path.join(QXDATA, 'catalog_v2' + QXCAT[2:].replace('nomerge', '_nomerge'), 'events.csv'))
        tt = pd.to_datetime(q.t, utc=True, format='mixed')
        q = q[tt.dt.year == YEAR].reset_index(drop=True)
        tt = tt[tt.dt.year == YEAR].reset_index(drop=True)
        q['t'] = tt.astype('int64') / 1e9
        q['month'] = tt.dt.month
        # same column names as v1; confidence = calibrated P(correct) from validate_catalog.py >= 0.8
        cal = json.load(open(os.path.join(QXDATA, 'catalog_v2_nomerge', 'validation.json')))['calibration']
        q['p_correct'] = 1 / (1 + np.exp(-(cal['a'] + cal['b'] * q.score)))
        q = q.rename(columns={'label': 'most_common_class', 'n_sta': 'num_stations'}).assign(
            high_confidence=q.p_correct >= 0.8, stations=q.stations.str.replace(r'\w+\.', '', regex=True).str.split(','))
    q['n_bin'] = pd.cut(q.num_stations, [0, 3, 4, 6, 10, 99], labels=['3', '4', '5-6', '7-10', '>10'])
    return q.sort_values('t').reset_index(drop=True)


def load_ours(kind):
    e = pd.read_csv(os.path.join(OUT, 'loc', f'{kind}_corr.csv'))
    e['t'] = e.t0.fillna(pd.to_datetime(e.gamma_time, utc=True, format='mixed').astype('int64') / 1e9)
    e['ok'] = e.ok.astype('boolean').fillna(False).astype(bool)
    e['good'] = e.ok & (e.n_sta >= 6) & (e.rms <= 1.0) & (e.gap <= 180)
    return e


def match(e, q):
    """Our event -> index of the QX event in its window closest to the -50 s peak (or -1);
    QX event -> best (good first) our event matching it."""
    qt = q.t.values
    lo = np.searchsorted(qt, e.t.values + LO)
    hi = np.searchsorted(qt, e.t.values + HI)
    qi = np.full(len(e), -1)
    for k, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            qi[k] = a + np.argmin(np.abs(qt[a:b] - e.t.values[k] - PEAK))
    e = e.assign(qx=qi)
    hit = e[e.qx >= 0].sort_values('good', ascending=False).drop_duplicates('qx')
    q = q.assign(matched=False, matched_good=False)
    q.loc[hit.qx.values, 'matched'] = True
    q.loc[hit.qx.values, 'matched_good'] = hit.good.values
    return e, q


def pick_support(q):
    """Number of the QX event's stations with one of our picks in [t + PW0, t + PW1)."""
    n = np.zeros(len(q), int)
    for f in sorted(glob.glob(os.path.join(OUT, 'picks', '*.csv'))):
        p = pd.read_csv(f)
        day = os.path.basename(f)[:10]
        sel = np.where(pd.to_datetime(q.t, unit='s').dt.strftime('%Y-%m-%d').values == day)[0]
        if not len(p) or not len(sel):
            continue
        p['t'] = pd.to_datetime(p.time.str.replace('Z', ''), utc=True, format='mixed').astype('int64') / 1e9
        by = {s: np.sort(g.t.values) for s, g in p.groupby('sta')}
        for i in sel:
            t = q.t.values[i]
            sts = q.stations.iloc[i]
            sts = sts if not isinstance(sts, str) else eval(sts)
            c = 0
            for s in sts:
                a = by.get(s)
                if a is not None:
                    k = np.searchsorted(a, t + PW0)
                    c += k < len(a) and a[k] < t + PW1
            n[i] = c
    return n


def main():
    q = load_qx()
    os.makedirs(CMP, exist_ok=True)
    L = []
    e, qm = match(load_ours('real'), q)
    L.append(f'QX catalog {QXCAT}')
    L.append(f'QX {YEAR}: {len(q)} events {q.most_common_class.value_counts().to_dict()}; ours: {len(e)} events, '
             f'{int(e.ok.sum())} located, {int(e.good.sum())} good (>=6 sta, rms<=1 s, gap<=180)')
    L.append(f'match window: QX time in [origin {LO:+.0f}, {HI:+.0f}) s')
    L.append('\n-- ours matched by QX (real vs null = chance) --')
    rate = lambda x: f'{x.mean() * 100:5.1f}% of {len(x)}'
    L.append(f'real all  {rate(e.qx >= 0)}   good {rate(e.qx[e.good] >= 0)}')
    nul = []
    for k in NULLS:
        en, _ = match(load_ours(k), q)
        nul.append(en)
    en = pd.concat(nul, ignore_index=True)
    L.append(f'null all  {rate(en.qx >= 0)}   good {rate(en.qx[en.good] >= 0)}  (5 nulls pooled, {len(en) / 5:.0f}/null)')
    e['qx_class'] = np.where(e.qx >= 0, q.most_common_class.values[np.maximum(e.qx, 0)], 'none')
    L.append('real matched, by QX class: ' + str(e.qx_class.value_counts().to_dict()))
    # chance rate for a random time: fraction of the year covered by some QX event's window
    rnd = np.random.default_rng(0).uniform(q.t.min(), q.t.max(), 200000)
    a = np.searchsorted(q.t.values, rnd + LO)
    b = np.searchsorted(q.t.values, rnd + HI)
    L.append(f'random times matched: {(b > a).mean() * 100:.1f}%')

    L.append('\n-- QX matched by ours --')
    L.append(f'all {rate(qm.matched)}; matched by good event {rate(qm.matched_good)}')
    for col in ['most_common_class', 'n_bin', 'high_confidence']:
        g = qm.groupby(col, observed=True).matched.agg(['mean', 'size'])
        L.append(f'by {col}: ' + ', '.join(f'{i}: {r["mean"] * 100:.1f}% of {int(r["size"])}' for i, r in g.iterrows()))
    g = qm.groupby(qm.month).matched.mean() * 100
    L.append('by month %: ' + ' '.join(f'{int(m)}:{v:.0f}' for m, v in g.items()))

    qm['n_ourpick'] = pick_support(qm)
    # chance: same QX station sets, times moved +3 h (no real event behind them, mostly)
    sh = qm[['t', 'stations']].sample(5000, random_state=0).assign(t=lambda d: d.t + 3 * 3600)
    ns = pick_support(sh.reset_index(drop=True))
    L.append(f'\nchance pick support (QX times +3 h, 5000): >= 4 stations {np.mean(ns >= 4) * 100:.1f}%, mean {ns.mean():.2f} stations')
    qm['why'] = np.where(qm.matched, 'matched', np.where(qm.n_ourpick >= 4, 'assoc_reject', 'picker_miss'))
    qm['grade'] = np.where(qm.matched_good, 'A', np.where(qm.matched | (qm.n_ourpick >= 4), 'B', 'C'))
    L.append('\n-- unmatched QX: picker miss vs associator reject (>= 4 QX stations with our picks) --')
    L.append(str(qm.why.value_counts().to_dict()))
    L.append(str(pd.crosstab(qm.most_common_class, qm.why, normalize='index').mul(100).round(1)))
    L.append('frac of QX stations with our pick (unmatched): ' +
             str((qm.n_ourpick / qm.num_stations)[~qm.matched].describe().round(2).to_dict()))
    L.append('\n-- grades (A: matched by good event, B: matched or >= 4 stations picked, C: no support) --')
    L.append(str(pd.crosstab(qm.most_common_class, qm.grade, margins=True)))
    L.append(str(pd.crosstab(qm.n_bin, qm.grade, normalize='index').mul(100).round(1)))
    L.append(str(pd.crosstab(qm.high_confidence, qm.grade, normalize='index').mul(100).round(1)))

    qm.drop(columns=['n_bin']).to_csv(os.path.join(CMP, 'qx_graded.csv'), index=False)
    e.to_csv(os.path.join(CMP, 'ours_matched.csv'), index=False)
    s = '\n'.join(L)
    open(os.path.join(CMP, 'summary.txt'), 'w').write(s + '\n')
    print(s, flush=True)


if __name__ == '__main__':
    main()
