"""Threshold sweep of trained su pickers on the dev split (never test).

Same whole-clip stitching as evaluate.py; the stitched probability is computed
once per clip and re-picked at each threshold.  su traces: recall, MAE,
pre-onset false picks per hour.  Earthquakes: share of the bank's dev clips
with any pick (the only bank split the picker never trained on).

Output: data/qc/threshold_sweep/dev_sweep.csv (one row per run x threshold)

Usage:  python scripts/su_threshold_sweep.py --runs v1_gaussian v2_eq_gaussian
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, clip_probability, other_arrivals, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'threshold_sweep')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--thresholds', type=float, nargs='+',
                    default=[round(t, 2) for t in np.arange(0.1, 0.951, 0.05)])
    ap.add_argument('--min-sep-s', type=float, default=5.0)
    args = ap.parse_args()

    cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_model.yaml'))['eval']
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    tol, min_sep = cfg['tolerance_s'] * SR, int(args.min_sep_s * SR)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split == 'dev'].to_numpy()
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    eq_idx = bank.metadata.index[bank.metadata.split == 'dev'].to_numpy()
    print(f'dev: {len(idx)} traces; eq dev: {len(eq_idx)} clips', flush=True)

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for run in args.runs:
        model = SuSpecPicker.load(os.path.join(RUNS, run, args.ckpt)).to(device).eval()
        su = []
        for i in idx:
            x, m = data.get_sample(int(i))
            first = float(m['trace_first_arrival_sample'])
            arr = np.concatenate([[first], other_arrivals(m['trace_other_arrival_samples'])])
            su.append((clip_probability(model, x, device), first, arr))
        eq = []
        for i in eq_idx:
            x, m = bank.get_sample(int(i))
            eq.append((clip_probability(model, x, device), float(m['trace_p_arrival_sample'])))

        rows += score(run, args.ckpt, su, eq, args.thresholds, tol, min_sep)
        save(rows)


def score(run, ckpt, su, eq, thresholds, tol, min_sep):
    """Sweep rows for stitched probabilities: su = [(p, first, arrivals)], eq = [(p, p_sample)]."""
    out = []
    for th in thresholds:
        hit, err, pre, pre_s = 0, [], 0, 0.0
        for p, first, arr in su:
            at = picks(p, th, min_sep)
            d = at - first
            close = np.abs(d) <= tol
            if close.any():
                hit += 1
                err.append(abs(d[close]).min() / SR)
            near = np.array([np.abs(arr - a).min() <= tol for a in at], dtype=bool)
            pre += int(((~near) & (at < first - tol)).sum())
            pre_s += max(first - tol, 0) / SR
        eq_any = eq_near = 0
        for p, pp in eq:
            at = picks(p, th, min_sep)
            eq_any += len(at) > 0
            eq_near += bool(len(at) and np.abs(at - pp).min() <= 3 * SR)
        row = dict(run=run, ckpt=ckpt, threshold=th, recall=hit / len(su),
                   mae_s=float(np.mean(err)) if err else np.nan,
                   pre_fp_per_hr=pre / (pre_s / 3600),
                   eq_fp=eq_any / len(eq), eq_fp_near_p=eq_near / len(eq))
        out.append(row)
        print(' '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}'
                       for k, v in row.items()), flush=True)
    return out


def save(rows):
    """Merge into dev_sweep.csv, replacing earlier rows of the same run, ckpt and threshold."""
    path, new = os.path.join(OUT, 'dev_sweep.csv'), pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        key = ['run', 'ckpt', 'threshold']
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


if __name__ == '__main__':
    main()
