"""Dev recall by dominant-frequency band, per model (Marine item 3, 2026-10-07).

Does the spectral-tilt / high-frequency oversampling training help the
high-frequency su onsets the picker misses? Each run is scored on the dev clips
with the usual 20 s / 10 s stitching and E veto 0.5, at its own operating point:
the threshold with the highest dev recall at <= 3 noise false picks per hour
(from its veto sweep), so models are compared at matched false picks.

Usage:  python scripts/su_hf_eval.py RUN [RUN ...]
Writes: data/qc/hf_eval/traces.csv (one row per run and dev trace; merged by run)
        data/qc/hf_eval/bands.csv  (recall per run and band, Wilson 95% CI)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_eq_like import clip_pe                       # noqa: E402
from su_threshold_sweep import picks                 # noqa: E402
from surfcat.pick import augment as A                # noqa: E402
from surfcat.pick.evaluate import RUNS, SR           # noqa: E402
from surfcat.pick.model import SuSpecPicker          # noqa: E402
from surfcat.pick.training_set import REPO, load_dataset   # noqa: E402

OUT = os.path.join(REPO, 'data', 'qc', 'hf_eval')
TS = os.path.join(REPO, 'data', 'qc', 'threshold_sweep')
BANDS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12), (12, 20.1)]
VETO, MAX_FP = 0.5, 3.0


def sweep_file(run):
    return os.path.join(TS, 'dev_sweep_v4_veto.csv' if run == 'v4_eqclass_gaussian' else f'dev_sweep_{run}_veto.csv')


def operating_threshold(run):
    s = pd.read_csv(sweep_file(run))
    s = s[(s.run.str.endswith(f'veto{VETO}')) & (s.ckpt == 'best') & (s.pre_fp_per_hr <= MAX_FP)]
    return float(s.loc[s.recall.idxmax(), 'threshold'])


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_model.yaml'))['eval']
    tol = cfg['tolerance_s'] * SR
    dom = pd.read_csv(os.path.join(REPO, 'data', 'qc', 'train_snr', 'traces.csv')).set_index('trace_name')
    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split == 'dev'].to_numpy()
    rows = []
    for run in sys.argv[1:]:
        th = operating_threshold(run)
        model = SuSpecPicker.load(os.path.join(RUNS, run, 'best')).to('cuda').eval()
        for i in idx:
            x, m = data.get_sample(int(i))
            f = float(m['trace_first_arrival_sample'])
            pe = clip_pe(model, x, 'cuda')
            p = np.where(maximum_filter1d(pe[1], size=6 * SR + 1) >= VETO, 0.0, pe[0])
            at = picks(p, th, 5 * SR)
            d = np.abs(at - f)
            name = m['trace_name']
            rows.append(dict(run=run, threshold=th, trace_name=name, evid=m['source_evid'],
                             volcano=m['source_volcano'], dom_hz=dom.dom_hz.get(name, np.nan),
                             snr_db=dom.snr_db.get(name, np.nan), hit=bool((d <= tol).any()),
                             err_s=float(d[d <= tol].min() / SR) if (d <= tol).any() else np.nan))
        print(run, 'thr', th, 'recall', np.mean([r['hit'] for r in rows if r['run'] == run]), flush=True)
    new = pd.DataFrame(rows)
    path = os.path.join(OUT, 'traces.csv')
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.run.isin(new.run.unique())], new], ignore_index=True)
    new.to_csv(path, index=False)
    out = []
    for run, g in new.groupby('run'):
        for lo, hi in [(0, 99)] + BANDS:
            b = g[(g.dom_hz > lo) & (g.dom_hz <= hi)] if hi < 99 else g
            k, n = int(b.hit.sum()), len(b)
            ci = wilson(k, n)
            out.append(dict(run=run, band='all' if hi == 99 else f'{lo:g}-{min(hi, 20):g}', n=n, hits=k,
                            recall=k / n if n else np.nan, lo=ci[0], hi=ci[1], threshold=g.threshold.iloc[0]))
    pd.DataFrame(out).to_csv(os.path.join(OUT, 'bands.csv'), index=False)
    print(pd.DataFrame(out).pivot(index='band', columns='run', values='recall').round(3).to_string())


if __name__ == '__main__':
    main()
