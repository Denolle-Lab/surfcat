"""Score models on an augmented sealed test set (Marine, 2026-10-12 item 1).

Test traces go through the training augmentation (config/su_picker_augment.yaml,
same blocks and probabilities, random onset window included) so models are
compared under the same perturbations they were trained with.  Nothing from
train leaks in: event-stack donors and real-noise clips come from the test
split itself, earthquakes from the eq bank's dev split (the bank has no test
split).

Every window is drawn once, with a seed per (trace, pass), and every model
scores the identical window.  Each augmented window is paired with the clean
window at the same start in the same clip (no augmentation), so the
clean -> augmented drop is paired.  Windows are scored on their own (one
120 s window, no stitching): absolute numbers are not the clip-level numbers
of su_clean_compare.py, the paired difference is the point.

Threshold per run = its clean-set dev threshold from clean_compare/summary.csv.
3-class runs use the E veto 0.5.  A window hit = a pick within 2 s of the
target's first arrival in the window; a false pick = a pick > 2 s from every
labelled su arrival (so picks on an overlaid earthquake count).

Usage:  python scripts/su_aug_test.py score [--passes 3] [--split test]
        python scripts/su_aug_test.py summary
Out:    data/qc/aug_test/{windows.csv.gz, summary.csv, by_step.csv}
"""
import argparse
import os
import zlib

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter1d

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, bootstrap, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'aug_test')
CFG = os.path.join(REPO, 'config', 'su_picker_augment.yaml')
PAIRS = [('v4 s0', 'v4_scratch_eqclass_gaussian', 'v4c_s0'), ('v4 s1', 'v4s_s1', 'v4c_s1'),
         ('v3 s0', 'v3_scratch_eqpeak01_gaussian', 'v3c_s0'), ('v3 s1', 'v3s_s1', 'v3c_s1')]
RUN_LIST = [r for p in PAIRS for r in p[1:]] + ['v4_eqclass_gaussian']
TOL, MIN_SEP, VETO = 2 * SR, 5 * SR, 0.5
STEPS = ['stack', 'noise_window', 'eq_negative', 'eq_overlay', 'real_noise', 'bandwidth',
         'component_dropout', 'gap', 'polarity_flip']


def heldout_pipeline(data, bank, cfg, split, rng):
    """build_pipeline('train') with every source pool taken from held-out data."""
    w, a, eq = cfg['window'], cfg['augment'], cfg['augment']['earthquake']
    meta = data.metadata
    idx = meta.index[meta.split == split].to_numpy()
    scr = a['event_stack'].get('donor_screen', {})
    donors = A.clean_donors(data, idx, scr.get('burst', 3.0), scr.get('rel_amp', 0.2), cache=None)
    held = meta[meta.split == split]
    nbank = {k: g.index.to_list() for k, g in held.groupby(['station_network_code', 'station_code'])}
    noise = A.RealNoise(data, nbank, p=a['real_noise']['p'], snr_db=tuple(a['real_noise']['snr_db']),
                        noise_gap_s=w['noise_gap_s'], rng=rng)
    by_sta = A.eq_bank_by_station(bank.metadata, 'dev')
    return [
        A.TagIndex(data), A.CollectArrivals(),
        A.EventStack(data, donors, p=a['event_stack']['p'], delay_s=tuple(a['event_stack']['delay_s']),
                     amp_ratio=tuple(a['event_stack']['amp_ratio']),
                     taper_s=a['event_stack'].get('taper_s', 5.0), rng=rng),
        A.KeepClip(noise),
        A.OnsetWindow(int(w['length_s'] * SR), int(w['margin_s'] * SR), p_noise=w['p_noise'],
                      noise_gap_s=w['noise_gap_s'], rng=rng),
        A.EqNegative(bank, by_sta, p=eq['p_negative'], rng=rng),
        A.EqOverlay(bank, by_sta, p=eq['p_overlay'], amp_ratio=tuple(eq['amp_ratio']),
                    guard_s=eq['guard_s'], rng=rng, max_noise_ratio=eq.get('max_noise_ratio')),
        noise,
        A.BandwidthSim(p=a['bandwidth']['p'], rates=tuple(a['bandwidth']['rates_hz']), rng=rng),
        A.ComponentDropout(p=a['component_dropout']['p'], rng=rng),
        A.Gaps(p=a['gaps']['p'], length_s=tuple(a['gaps']['length_s']), rng=rng),
        A.PolarityGain(p_flip=a['polarity_gain']['p_flip'], gain_db=tuple(a['polarity_gain']['gain_db']),
                       rng=rng),
    ]


def norm(x):
    x = x.astype(np.float64)
    x = x - x.mean(-1, keepdims=True)
    return x / (x.std(-1, keepdims=True) + 1e-10)


@torch.no_grad()
def prob(model, w, dev):
    """P per window (N, n), E-vetoed for 3-class models."""
    pr = torch.softmax(model(torch.from_numpy(w).float().to(dev), logits=True), 1).cpu().numpy()
    if model.n_classes == 3:
        return np.where(maximum_filter1d(pr[:, 2], size=6 * SR + 1, axis=-1) >= VETO, 0.0, pr[:, 0])
    return pr[:, 0]


def score_window(p, thr, arr, target):
    at = picks(p, thr, MIN_SEP)
    near = np.array([arr.size and np.abs(arr - a).min() <= TOL for a in at], dtype=bool)
    hit = target is not None and bool((np.abs(at - target) <= TOL).any())
    return hit, int((~near).sum()) if at.size else 0


def score(passes, split):
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda'
    cfg = A.load_config(CFG)
    data = load_dataset(cache='full')
    bank = load_bank(os.path.join(REPO, cfg['augment']['earthquake']['bank']), cache='full')
    rng = np.random.default_rng(0)
    pipe = heldout_pipeline(data, bank, cfg, split, rng)
    thr = pd.read_csv(os.path.join(REPO, 'data', 'qc', 'clean_compare', 'summary.csv'))
    thr = thr[thr.eval_set == 'clean'].set_index('run').thr.to_dict()
    models = {r: SuSpecPicker.load(os.path.join(RUNS, r, 'best')).to(dev).eval() for r in RUN_LIST}
    meta = data.metadata
    rows = []
    idx = meta.index[meta.split == split].to_numpy()
    for k in range(passes):
        for i in idx:
            name = meta.trace_name[i]
            rng.bit_generator.state = np.random.PCG64(zlib.crc32(f'{name}|{k}'.encode())).state
            clip, m = data.get_sample(int(i))
            state = {'X': (clip.copy(), m)}
            for step in pipe:
                step(state)
            x, m = state['X']
            s, n = int(m['_window_start']), x.shape[-1]
            augs = m.get(A.AUGS, ())
            arr = m[A.ARR][(m[A.ARR] >= -TOL) & (m[A.ARR] < n + TOL)]
            neg = 'eq_negative' in augs or 'noise_window' in augs
            first = float(m['trace_first_arrival_sample']) - s
            target = None if neg else first
            # clean twin: same clip, same start, no augmentation (an onset window
            # whenever the augmented one is, the raw su window under eq_negative)
            c_arr = A.CollectArrivals()
            c_state = {'X': (clip, dict(m))}
            c_arr(c_state)
            carr = c_state['X'][1][A.ARR] - s
            ctarget = first if 0 <= first < n and 'noise_window' not in augs else None
            w = np.stack([norm(x), norm(clip[:, s:s + n])])
            base = dict(trace_name=name, source_id=m['source_id'], era=m['source_era'],
                        volcano=m['source_volcano'], split=split, k=k, augs='|'.join(augs),
                        snr_target=m.get('_snr_db_target', np.nan), negative=neg,
                        target_s=np.nan if target is None else first / SR)
            for r, model in models.items():
                pa, pc = prob(model, w, dev)
                ha, fa = score_window(pa, thr[r], arr, target)
                hc, fc = score_window(pc, thr[r], carr, ctarget)
                rows.append(dict(base, run=r, thr=thr[r], hit_aug=ha, fp_aug=fa,
                                 any_aug=bool(picks(pa, thr[r], MIN_SEP).size),
                                 hit_clean=hc, fp_clean=fc, clean_has_onset=ctarget is not None))
        print('pass', k, 'done', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'windows.csv.gz'), index=False)


def stats(g):
    on = g[~g.negative]
    eqn = g[g.augs.str.contains('eq_negative')]
    hrs = len(g) * 120 / 3600
    con = g[g.clean_has_onset]
    return dict(recall_aug=on.hit_aug.mean(), recall_clean=con.hit_clean.mean(),
                recall_drop=on.hit_clean.mean() - on.hit_aug.mean(),
                fp_h_aug=g.fp_aug.sum() / hrs, fp_h_clean=g.fp_clean.sum() / hrs,
                eq_neg_picked=eqn.any_aug.mean() if len(eqn) else np.nan)


def summary():
    t = pd.read_csv(os.path.join(OUT, 'windows.csv.gz'))
    t['augs'] = t.augs.fillna('')
    out = []
    for r, g in t.groupby('run', sort=False):
        ci = bootstrap(g, lambda h: {k: v for k, v in stats(h).items() if k.startswith('recall')}, n=500)
        row = dict(run=r, thr=g.thr.iloc[0], n_windows=len(g), **stats(g))
        row.update({f'{k}_{e}': v[j] for k, v in ci.items() for j, e in enumerate(('lo', 'hi'))})
        for sub, h in [('2023', g[g.era == '2023-']), ('hood', g[(g.volcano == 'Mt_Hood') & (g.era != '2023-')])]:
            row[f'recall_aug_{sub}'] = h[~h.negative].hit_aug.mean()
            row[f'recall_clean_{sub}'] = h[h.clean_has_onset].hit_clean.mean()
        out.append(row)
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    by = []
    for r, g in t.groupby('run', sort=False):
        on = g[~g.negative]
        for st in STEPS:
            h = on[on.augs.str.split('|').apply(lambda a: st in a)]
            if len(h):
                by.append(dict(run=r, step=st, n=len(h), recall_aug=h.hit_aug.mean(),
                               recall_clean=h.hit_clean.mean(), fp_per_win=h.fp_aug.mean()))
        h = on[on.augs == '']
        by.append(dict(run=r, step='none', n=len(h), recall_aug=h.hit_aug.mean(),
                       recall_clean=h.hit_clean.mean(), fp_per_win=h.fp_aug.mean()))
    pd.DataFrame(by).to_csv(os.path.join(OUT, 'by_step.csv'), index=False)
    pd.set_option('display.width', 250)
    print(s.round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['score', 'summary'])
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--split', default='test')
    a = ap.parse_args()
    score(a.passes, a.split) if a.cmd == 'score' else summary()
