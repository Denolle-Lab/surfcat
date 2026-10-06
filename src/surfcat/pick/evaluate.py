"""Test-split evaluation of trained su pickers on whole clips.

Each 600 s test clip is covered by 120 s windows (stride 20 s), each window
std-normalised like training; the P probability is stitched by taking the
maximum over windows, ignoring each window's outer `edge_s` (the model never
saw an onset there) except at the clip ends.  Picks are peaks above the
threshold at least `min_sep_s` apart.

Per trace:
  hit        a pick within tolerance of the labelled first arrival
  error_s    pick - first arrival for the closest such pick
  pre_fp     picks that start before (first arrival - tolerance) and are not
             near another labelled su arrival: false picks in pre-onset noise
             (noise windows can still hold unlabelled events)
  post_extra picks after the first arrival not near a labelled arrival (coda,
             later phases); reported, not counted as false detections

Earthquakes: the bank's dev split (the test split never existed for the bank;
dev eq clips were only logged during training, never used to pick a model),
same stitching, any pick = false.

Bootstrap CIs resample events (source_id), so traces of one event move
together.

Usage:  python -m surfcat.pick.evaluate --runs v1_gaussian v2_eq_gaussian [--ckpt best]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset

RUNS = os.path.join(REPO, 'models', 'su_picker')
SR = int(A.SR)
STRIDE, EDGE = 2000, 1000   # 20 s / 10 s, chosen on dev (scripts/su_stitch_check.py)


def window_starts(n, win, stride, offset=0):
    """Window starts every `stride` from `offset`, plus the clip's first and
    last window so both ends are covered."""
    starts = sorted(set([0] + list(range(offset, max(n - win, 0) + 1, stride)) + [max(n - win, 0)]))
    return starts


@torch.no_grad()
def clip_stitch(model, x, device, classes=(0,), win=12000, stride=STRIDE, edge=EDGE,
                offset=0, batch=64):
    """Stitched class probabilities (len(classes), n) for one (3, n) clip.

    Max over windows, ignoring each window's outer `edge` samples except at the
    clip ends.  The edge must be wide: a window that starts on (or just after)
    an onset sees coda with no pre-onset noise and fires at its first unblanked
    sample, which then out-scores the true pick from a neighbouring window.
    `stride` must stay <= win - 2 * edge so every sample is interior somewhere.
    """
    n = x.shape[-1]
    assert stride <= win - 2 * edge
    starts = window_starts(n, win, stride, offset)
    w = np.stack([x[:, s:s + win] for s in starts]).astype(np.float64)
    w = w - w.mean(-1, keepdims=True)
    w = w / (w.std(-1, keepdims=True) + 1e-10)
    probs = []
    for i in range(0, len(w), batch):
        logits = model(torch.from_numpy(w[i:i + batch]).float().to(device), logits=True)
        probs.append(torch.softmax(logits, 1)[:, list(classes)].cpu().numpy())
    probs = np.concatenate(probs)
    out = np.zeros((len(classes), n))
    for s, p in zip(starts, probs):
        lo = 0 if s == 0 else edge
        hi = win if s + win >= n else win - edge
        out[:, s + lo:s + hi] = np.maximum(out[:, s + lo:s + hi], p[:, lo:hi])
    return out


def clip_probability(model, x, device, **kw):
    """Stitched P probability (n,) for one (3, n) clip."""
    return clip_stitch(model, x, device, classes=(0,), **kw)[0]


def picks(p, threshold, min_sep):
    at, _ = find_peaks(p, height=threshold, distance=min_sep)
    return at


def other_arrivals(v):
    return np.asarray(A._other_arrivals(v), dtype=float)


def eval_su(model, data, idx, device, threshold, tol, min_sep):
    rows = []
    meta = data.metadata
    for i in idx:
        x, m = data.get_sample(int(i))
        p = clip_probability(model, x, device)
        at = picks(p, threshold, min_sep)
        first = float(m['trace_first_arrival_sample'])
        arrivals = np.concatenate([[first], other_arrivals(m['trace_other_arrival_samples'])])
        near_any = np.array([np.abs(arrivals - a).min() <= tol for a in at], dtype=bool)
        d = at - first
        close = np.abs(d) <= tol
        pre = (~near_any) & (at < first - tol)
        rows.append(dict(
            trace_name=m['trace_name'], source_id=m['source_id'],
            station=f"{m['station_network_code']}.{m['station_code']}",
            n_comp=int(m['trace_n_components']), volcano=m['source_volcano'],
            hit=bool(close.any()),
            error_s=float(d[close][np.abs(d[close]).argmin()] / SR) if close.any() else np.nan,
            peak=float(p[max(int(first - tol), 0):int(first + tol) + 1].max()),
            pre_fp=int(pre.sum()), pre_s=max(first - tol, 0) / SR,
            post_extra=int(((~near_any) & (at > first + tol)).sum()),
            n_picks=len(at)))
    return pd.DataFrame(rows)


def eval_eq(model, bank, idx, device, threshold, min_sep):
    rows = []
    for i in idx:
        x, m = bank.get_sample(int(i))
        p = clip_probability(model, x, device)
        at = picks(p, threshold, min_sep)
        pp = float(m['trace_p_arrival_sample'])
        rows.append(dict(trace_name=m['trace_name'], source_id=m['source_id'],
                         source_type=m['source_type'], magnitude=m['source_magnitude'],
                         distance_km=m['path_ep_distance_km'], n_picks=len(at),
                         any_pick=len(at) > 0, peak=float(p.max()),
                         near_p=bool(len(at) and np.abs(at - pp).min() <= 3 * SR)))
    return pd.DataFrame(rows)


def su_summary(t):
    hits = t[t.hit]
    return dict(recall=t.hit.mean(), mae_s=hits.error_s.abs().mean(),
                median_err_s=hits.error_s.median(),
                pre_fp_per_hr=t.pre_fp.sum() / (t.pre_s.sum() / 3600),
                traces_with_pre_fp=(t.pre_fp > 0).mean(),
                post_extra_per_trace=t.post_extra.mean())


def bootstrap(t, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in t.groupby('source_id')]
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        stats.append(fn(pd.concat([groups[j] for j in pick])))
    s = pd.DataFrame(stats)
    return {k: (float(s[k].quantile(0.025)), float(s[k].quantile(0.975))) for k in s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--split', default='test')
    ap.add_argument('--min-sep-s', type=float, default=5.0)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--boot', type=int, default=1000)
    args = ap.parse_args()

    cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_model.yaml'))['eval']
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    threshold, tol, min_sep = cfg['threshold'], cfg['tolerance_s'] * SR, int(args.min_sep_s * SR)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split == args.split].to_numpy()
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    eq_idx = bank.metadata.index[bank.metadata.split == 'dev'].to_numpy()
    if args.limit:
        idx, eq_idx = idx[:args.limit], eq_idx[:args.limit]
    print(f'{args.split}: {len(idx)} traces, {meta.loc[idx].source_id.nunique()} events; '
          f'eq dev: {len(eq_idx)} clips', flush=True)

    summary = {}
    for run in args.runs:
        model = SuSpecPicker.load(os.path.join(RUNS, run, args.ckpt)).to(device).eval()
        out = os.path.join(RUNS, run, f'{args.split}_eval_{args.ckpt}')
        os.makedirs(out, exist_ok=True)
        t = eval_su(model, data, idx, device, threshold, tol, min_sep)
        e = eval_eq(model, bank, eq_idx, device, threshold, min_sep)
        t.to_csv(os.path.join(out, 'traces.csv'), index=False)
        e.to_csv(os.path.join(out, 'eq_dev.csv'), index=False)
        s = su_summary(t)
        s.update(eq_fp=e.any_pick.mean(), eq_fp_near_p=e.near_p.mean())
        ci = bootstrap(t, su_summary, n=args.boot)
        ci.update(bootstrap(e, lambda g: dict(eq_fp=g.any_pick.mean()), n=args.boot))
        summary[run] = dict(point=s, ci95=ci)
        with open(os.path.join(out, 'summary.json'), 'w') as f:
            json.dump(summary[run], f, indent=1)
        print(run, ' '.join(f'{k} {v:.3f} [{ci[k][0]:.3f},{ci[k][1]:.3f}]' if k in ci else f'{k} {v:.3f}'
                            for k, v in s.items()), flush=True)


if __name__ == '__main__':
    main()
