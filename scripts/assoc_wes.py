"""Check the associated events against Wes Thelen's surface-flow catalog (section 27).

PNSN, ESEC and ComCat leave most associated events unexplained ("other", 30-45 per day). Wes's
catalog (scripts/wes_catalog.py; UTC; Rainier, St Helens, Hood) lists surface events picked by
eye, many of which PNSN never catalogued. In the association windows it holds 49 events. For the
config each associator uses in section 27 (best ESEC + su recall on dev with <= 30 other events a
day), per associator and model, over all windows (dev and test):

  wes_found   Wes events with an associated origin in [start - 30 s, max(start + 60 s, end)]
  uncat       the Wes events that are in no PNSN / ESEC catalog (no su or ESEC truth match), and
              how many of those each associator finds: real surface events it finds that the
              catalogs miss
  other_wes   "other" events (assoc_eval.classify) that match a Wes event: a lower bound on the
              real events among the "other", since Wes lists the larger events only

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/assoc_wes.py
Out: data/assoc/eval/wes_check.csv, data/assoc/eval/wes_events.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assoc_eval import A, DST, classify, truth, ts  # noqa: E402

BEFORE, AFTER = 30, 60
BUDGET = 30


def main():
    G = pd.read_csv(os.path.join(A, 'groups.csv'))
    G['t0s'], G['t1s'] = ts(G.t0), ts(G.t1)
    w = pd.read_csv(os.path.join(A, '..', 'reference', 'wes', 'wes_events.csv')).dropna(subset=['t_start'])
    w['ts'] = ts(w.t_start)
    w['te'] = np.maximum(w.ts + AFTER, np.where(w.t_end.notna(), ts(w.t_end.fillna(w.t_start)), 0))
    es, su, eq = truth()
    rows = []
    for g in G.itertuples():
        q = w[(w.volcano == g.volc) & (w.ts >= g.t0s) & (w.ts <= g.t1s)]
        for r in q.itertuples():
            kind = classify(np.array([r.ts]), g.group, eq, su, es)[0][0]
            rows.append(dict(group=g.group, volcano=g.volc, t_start=r.t_start, ts=r.ts, te=r.te, remark=r.remark,
                             catalog=kind if kind in ('esec', 'su') else 'none'))
    W = pd.DataFrame(rows)
    S = pd.read_csv(os.path.join(DST, 'summary.csv'))
    dev = S[(S.split == 'dev') & (S.other_per_day <= BUDGET)].copy()
    dev['score'] = dev.esec_recall + dev.su_recall
    sel = dev.loc[dev.groupby(['assoc', 'model']).score.idxmax()][['assoc', 'model', 'cfg']]
    out = []
    for r in sel.itertuples():
        found = np.zeros(len(W), bool)
        n_other = n_other_wes = 0
        for g in G.group:
            f = os.path.join(A, 'out', r.assoc, r.model, r.cfg, f'{g}.csv')
            E = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['time'])
            t = ts(E.time) if len(E) else np.array([])
            kind = classify(t, g, eq, su, es)[0]
            iw = np.where(W.group == g)[0]
            for i in iw:
                found[i] |= bool(((t >= W.ts[i] - BEFORE) & (t <= W.te[i])).any())
            oth = t[kind == 'other']
            n_other += len(oth)
            for x in oth:
                n_other_wes += bool(((x >= W.ts[iw] - BEFORE) & (x <= W.te[iw])).any())
        W[f'{r.assoc}_{r.model}'] = found
        unc = (W.catalog == 'none').values
        out.append(dict(assoc=r.assoc, model=r.model, cfg=r.cfg, wes_n=len(W), wes_found=int(found.sum()),
                        uncat_n=int(unc.sum()), uncat_found=int(found[unc].sum()), other=n_other, other_wes=n_other_wes))
    pd.DataFrame(out).to_csv(os.path.join(DST, 'wes_check.csv'), index=False)
    W.to_csv(os.path.join(DST, 'wes_events.csv'), index=False)
    print(W.catalog.value_counts().to_string())
    print(pd.DataFrame(out).to_string())


if __name__ == '__main__':
    main()
