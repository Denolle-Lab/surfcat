"""Old vs cleaned-data runs on dev + sealed test, on the old and the cleaned sets.

Cleaning (2026-10-09, splits/su_picker_v1_exclude_far.csv): ComCat explosion
uw61898676 + events whose first pick is > 50 km from every volcano summit.

Every run is scored once per trace on the OLD set (load_dataset(exclude=
EXCLUDE_LATE)); each trace carries `far` (in the new exclusion list), so the
cleaned set is the same table with far traces dropped.  3-class runs use the
E veto 0.5 (locked rule); 2-class runs none.  Threshold per run and set =
best dev recall with dev pre-onset FP <= 3/h (same rule as #scratch / #diag).
Test CIs: bootstrap over events.

Out: data/qc/clean_compare/{traces_<run>.csv.gz, eq_<run>.csv, summary.csv}

Usage:  python scripts/su_clean_compare.py score RUN [RUN ...]
        python scripts/su_clean_compare.py summary RUN [RUN ...]
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, bootstrap, clip_stitch, other_arrivals, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import EXCLUDE_FAR, EXCLUDE_LATE, REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'clean_compare')
THS = [0.01, 0.02, 0.03, 0.05, 0.07] + [round(t, 2) for t in np.arange(0.1, 0.951, 0.05)]
TOL, MIN_SEP, VETO, MAX_FP = 2 * SR, 5 * SR, 0.5, 3.0


def stitched(model, x, dev):
    """P probability, E-vetoed for 3-class models."""
    if model.n_classes == 3:
        p, e = clip_stitch(model, x, dev, classes=(0, 2))
        return np.where(maximum_filter1d(e, size=6 * SR + 1) >= VETO, 0.0, p)
    return clip_stitch(model, x, dev, classes=(0,))[0]


def score(run):
    dev = 'cuda'
    model = SuSpecPicker.load(os.path.join(RUNS, run, 'best')).to(dev).eval()
    data = load_dataset(cache='full', exclude=EXCLUDE_LATE)
    meta = data.metadata
    far = set(pd.read_csv(EXCLUDE_FAR).trace_name_original)
    rows = []
    for i in meta.index[meta.split.isin(['dev', 'test'])]:
        x, m = data.get_sample(int(i))
        p = stitched(model, x, dev)
        f = float(m['trace_first_arrival_sample'])
        arr = np.concatenate([[f], other_arrivals(m['trace_other_arrival_samples'])])
        base = dict(trace_name=m['trace_name'], source_id=m['source_id'], split=m['split'],
                    era=m['source_era'], volcano=m['source_volcano'],
                    far=m['trace_name_original'] in far, pre_s=max(f - TOL, 0) / SR)
        for th in THS:
            at = picks(p, th, MIN_SEP)
            d = at - f
            close = np.abs(d) <= TOL
            near = np.array([np.abs(arr - a).min() <= TOL for a in at], dtype=bool)
            rows.append(dict(base, thr=th, hit=bool(close.any()),
                             err_s=float(np.abs(d[close]).min() / SR) if close.any() else np.nan,
                             pre_fp=int(((~near) & (at < f - TOL)).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'traces_{run}.csv.gz'), index=False)
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    er = []
    for i in bank.metadata.index[bank.metadata.split == 'dev']:
        x, m = bank.get_sample(int(i))
        p = stitched(model, x, dev)
        er += [dict(trace_name=m['trace_name'], thr=th, any_pick=len(picks(p, th, MIN_SEP)) > 0)
               for th in THS]
    pd.DataFrame(er).to_csv(os.path.join(OUT, f'eq_{run}.csv'), index=False)
    print('scored', run, flush=True)


def stats(s):
    return dict(recall=s.hit.mean(), mae_s=s.err_s.mean(),
                fp_per_hr=s.pre_fp.sum() / (s.pre_s.sum() / 3600))


def summary(runs):
    out = []
    for run in runs:
        t = pd.read_csv(os.path.join(OUT, f'traces_{run}.csv.gz'))
        eq = pd.read_csv(os.path.join(OUT, f'eq_{run}.csv')).groupby('thr').any_pick.mean()
        for name, keep in [('old', t.thr.notna()), ('clean', ~t.far)]:
            s = t[keep]
            dv = s[s.split == 'dev'].groupby('thr').apply(lambda g: pd.Series(stats(g)))
            ok = dv[dv.fp_per_hr <= MAX_FP]
            th = ok.recall.idxmax() if len(ok) else dv.fp_per_hr.idxmin()
            row = dict(run=run, eval_set=name, thr=th, **{f'dev_{k}': v for k, v in dv.loc[th].items()},
                       eq_fp=eq.loc[th])
            for g, m in [('test', s.split == 'test'),
                         ('test_2023', (s.split == 'test') & (s.era == '2023-')),
                         ('test_hood', (s.split == 'test') & (s.era != '2023-'))]:
                tt = s[m & (s.thr == th)]
                pt, ci = stats(tt), bootstrap(tt, stats, n=1000)
                row.update({f'{g}_{k}': v for k, v in pt.items()})
                row.update({f'{g}_recall_lo': ci['recall'][0], f'{g}_recall_hi': ci['recall'][1],
                            f'{g}_n': len(tt)})
            out.append(row)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    path = os.path.join(OUT, 'summary.csv')
    new = pd.DataFrame(out)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.run.isin(runs)], new], ignore_index=True)
    new.to_csv(path, index=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    mode, runs = sys.argv[1], sys.argv[2:]
    for r in runs:
        if mode == 'score':
            score(r)
    summary(runs)
