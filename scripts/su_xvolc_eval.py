"""Cross-volcano comparison of the Rainier-only (r*) and volcano-balanced (a*)
models trained with Rainier-matched augmentation (Marine, 2026-10-12).

Windows (120 s, scored alone, no stitching), all from held-out data and the
Rainier augment config (config/su_picker_augment_rainier.yaml), fixed per
trace so every model sees identical windows:
  dev   one augmented window per dev trace (seed 0)
  test  PASSES augmented windows per test trace, each paired with the clean
        window at the same start in the same clip
Threshold per model, on augmented dev: best recall with <= 3 false picks per
window-hour.  R models use Rainier dev; A and reference models use the mean
over Rainier, St Helens and Newberry dev (equal weight).  Then applied once to
test, per volcano.  3-class models use the E veto 0.5.

Usage:  python scripts/su_xvolc_eval.py score [RUN ...]
        python scripts/su_xvolc_eval.py summary
Out:    data/qc/xvolc/{windows.csv.gz, scores_<run>.csv.gz, summary.csv}
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter1d

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, bootstrap, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'xvolc')
CFG = os.path.join(REPO, 'config', 'su_picker_augment_rainier.yaml')
NEW = [f'{d}{k}_s{s}' for d in 'ra' for k in '43' for s in range(3)]
REF = ['v4c_s0', 'v4c_s1', 'v3c_s0', 'v3c_s1']   # old augmentation, cleaned data, clean dev
THS = [0.02, 0.05, 0.07] + [round(t, 2) for t in np.arange(0.1, 0.951, 0.05)]
TOL, MIN_SEP, VETO, MAX_FP, PASSES = 2 * SR, 5 * SR, 0.5, 3.0, 3
DEV_VOLC = ['Mt_Rainier', 'Mt_St_Helens', 'Newberry']
TEST_VOLC = ['Mt_Rainier', 'Mt_Hood', 'Mt_St_Helens', 'Newberry']


def norm(x):
    x = x.astype(np.float64)
    x = x - x.mean(-1, keepdims=True)
    return (x / (x.std(-1, keepdims=True) + 1e-10)).astype(np.float32)


def make_windows(data, bank, cfg):
    """All dev + test windows as arrays, plus one metadata row per window."""
    meta = data.metadata
    X, rows = [], []
    for split, passes in (('dev', 1), ('test', PASSES)):
        idx = meta.index[meta.split == split].to_numpy()
        for k in range(passes):
            pipe = A.build_pipeline(data, split, cfg, seed=k, eq_bank=bank, augment_eval=True)[:-3]
            for i in idx:
                clip, m = data.get_sample(int(i))
                state = {'X': (clip.copy(), m)}
                for step in pipe:
                    step(state)
                x, m = state['X']
                s, n = int(m['_window_start']), x.shape[-1]
                augs = m.get(A.AUGS, ())
                neg = 'eq_negative' in augs or 'noise_window' in augs
                first = float(m['trace_first_arrival_sample']) - s
                arr = m[A.ARR][(m[A.ARR] >= -TOL) & (m[A.ARR] < n + TOL)]
                c = {'X': (clip, {k2: v for k2, v in m.items()})}
                A.CollectArrivals()(c)
                carr = c['X'][1][A.ARR] - s
                base = dict(trace_name=m['trace_name'], source_id=m['source_id'], split=split,
                            volcano=m['source_volcano'], era=m['source_era'], k=k, augs='|'.join(augs),
                            negative=neg, eq_neg='eq_negative' in augs,
                            target=np.nan if neg else first, arr=' '.join(f'{a:.0f}' for a in arr))
                X.append(norm(x))
                rows.append(dict(base, cond='aug'))
                if split == 'test':
                    X.append(norm(clip[:, s:s + n]))
                    ok = 0 <= first < n and 'noise_window' not in augs
                    rows.append(dict(base, cond='clean', negative=not ok, eq_neg=False,
                                     target=first if ok else np.nan, arr=' '.join(f'{a:.0f}' for a in carr)))
            print(split, 'pass', k, len(rows), flush=True)
    return np.stack(X), pd.DataFrame(rows)


@torch.no_grad()
def probs(model, X, dev, batch=128):
    out = []
    for i in range(0, len(X), batch):
        pr = torch.softmax(model(torch.from_numpy(X[i:i + batch]).to(dev), logits=True), 1).cpu().numpy()
        p = pr[:, 0]
        if model.n_classes == 3:
            p = np.where(maximum_filter1d(pr[:, 2], size=6 * SR + 1, axis=-1) >= VETO, 0.0, p)
        out.append(p.astype(np.float32))
    return np.concatenate(out)


def score_run(run, X, W, dev):
    model = SuSpecPicker.load(os.path.join(RUNS, run, 'best')).to(dev).eval()
    P = probs(model, X, dev)
    rows = []
    for j, w in enumerate(W.itertuples()):
        arr = np.array([float(a) for a in w.arr.split()]) if isinstance(w.arr, str) and w.arr else np.array([])
        for th in THS:
            at = picks(P[j], th, MIN_SEP)
            near = np.array([arr.size > 0 and np.abs(arr - a).min() <= TOL for a in at], dtype=bool)
            rows.append((j, th, bool(not np.isnan(w.target) and (np.abs(at - w.target) <= TOL).any()),
                         int((~near).sum()) if at.size else 0, bool(at.size)))
    s = pd.DataFrame(rows, columns=['w', 'thr', 'hit', 'fp', 'any'])
    s.to_csv(os.path.join(OUT, f'scores_{run}.csv.gz'), index=False)
    print('scored', run, flush=True)


def metrics(g):
    on = g[~g.negative]
    return dict(recall=on.hit.mean(), fp_h=g.fp.sum() / (len(g) * 120 / 3600),
                eq_picked=g[g.eq_neg]['any'].mean() if g.eq_neg.any() else np.nan, n=len(on))


def choose_thr(run, d):
    vols = ['Mt_Rainier'] if run.startswith('r') else DEV_VOLC
    best = None
    for th, g in d.groupby('thr'):
        m = [metrics(g[g.volcano == v]) for v in vols]
        rec, fp = np.mean([x['recall'] for x in m]), np.mean([x['fp_h'] for x in m])
        if fp <= MAX_FP and (best is None or rec > best[1]):
            best = (th, rec, fp)
    return best


def summary():
    W = pd.read_csv(os.path.join(OUT, 'windows.csv.gz'))
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, 'scores_*.csv.gz'))):
        run = os.path.basename(f)[7:-7]
        s = pd.read_csv(f).merge(W, left_on='w', right_index=True)
        d = s[(s.split == 'dev') & (s.cond == 'aug')]
        th, dev_rec, dev_fp = choose_thr(run, d)
        t = s[(s.split == 'test') & (s.thr == th)]
        row = dict(run=run, train=('Rainier' if run.startswith('r') else 'balanced' if run.startswith('a') else 'old aug'),
                   recipe='v4' if run[1] == '4' or run.startswith('v4') else 'v3', thr=th, dev_recall=dev_rec, dev_fp_h=dev_fp)
        for v in TEST_VOLC:
            for cond in ('aug', 'clean'):
                g = t[(t.volcano == v) & (t.cond == cond)]
                m = metrics(g)
                row[f'{v}_{cond}_recall'], row[f'{v}_{cond}_fp_h'] = m['recall'], m['fp_h']
                if cond == 'aug':
                    row[f'{v}_aug_eq_picked'] = m['eq_picked']
                    if v == 'Mt_Rainier':
                        ci = bootstrap(g[~g.negative], lambda h: {'r': h.hit.mean()}, n=500)['r']
                        row['Mt_Rainier_aug_lo'], row['Mt_Rainier_aug_hi'] = ci
        out.append(row)
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    cols = ['run', 'thr', 'dev_recall'] + [f'{v}_{c}_recall' for v in TEST_VOLC for c in ('aug', 'clean')] + ['Mt_Rainier_aug_fp_h', 'Mt_Rainier_aug_eq_picked']
    print(s[cols].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['score', 'summary'])
    ap.add_argument('runs', nargs='*')
    a = ap.parse_args()
    if a.cmd == 'summary':
        return summary()
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, 'windows.npy')
    if os.path.exists(cache):
        X, W = np.load(cache, mmap_mode='r'), pd.read_csv(os.path.join(OUT, 'windows.csv.gz'))
    else:
        cfg = A.load_config(CFG)
        data = load_dataset(cache='full')
        bank = load_bank(os.path.join(REPO, cfg['augment']['earthquake']['bank']), cache='full')
        X, W = make_windows(data, bank, cfg)
        np.save(cache, X)
        W.to_csv(os.path.join(OUT, 'windows.csv.gz'), index=False)
    for run in a.runs or (NEW + REF):
        score_run(run, np.asarray(X), W, 'cuda')


if __name__ == '__main__':
    main()
