"""Pretrained PhaseNet baselines on the su dev split (never test).

Same clips, stitching, pick rule and metrics as su_threshold_sweep.py, so the
rows sit next to the su picker runs in data/qc/threshold_sweep/dev_sweep.csv
(run = phasenet_<weights>, ckpt = pretrained).  PhaseNet's P channel is scored
against the su first arrival.  Windows: 3001 samples, stride 1000 (10 s), 5 s blanked
at inner window edges, so a window that starts on an onset cannot pick it late
(the su picker's 20 s / 10 s fix scaled to PhaseNet's 30 s window).

Usage:  python scripts/su_phasenet_baseline.py --weights original stead volpick v7
"""
import argparse
import os
import sys

import numpy as np
import seisbench.models as sbm
import torch

sys.path.insert(0, os.path.dirname(__file__))
from su_threshold_sweep import OUT, save, score  # noqa: E402

from surfcat.pick import augment as A  # noqa: E402
from surfcat.pick.eq_bank import load_bank  # noqa: E402
from surfcat.pick.evaluate import SR, other_arrivals, window_starts  # noqa: E402
from surfcat.pick.training_set import REPO, load_dataset  # noqa: E402

V7 = os.path.expanduser('~/phasenet-retrain/models/jma_wc_ft_global_v7.pt')


def load(name):
    if name != 'v7':
        return sbm.PhaseNet.from_pretrained(name)
    model = sbm.PhaseNet.from_pretrained('jma_wc')
    sd = torch.load(V7, map_location='cpu')['model']
    model.load_state_dict({k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')})
    return model


@torch.no_grad()
def clip_probability(model, x, device, win=3001, stride=1000, edge=500, batch=256):
    """Stitched PhaseNet P probability (n,) for one (3, n) ZNE clip."""
    n, ch = x.shape[-1], model.labels.index('P')
    starts = window_starts(n, win, stride)
    w = torch.from_numpy(np.stack([x[:, s:s + win] for s in starts]).astype(np.float32))
    probs = []
    for i in range(0, len(w), batch):
        b = model.annotate_batch_pre(w[i:i + batch].to(device), {})
        probs.append(model(b)[:, ch].cpu().numpy())
    probs = np.concatenate(probs)
    out = np.zeros(n)
    for s, p in zip(starts, probs):
        lo = 0 if s == 0 else edge
        hi = win if s + win >= n else win - edge
        out[s + lo:s + hi] = np.maximum(out[s + lo:s + hi], p[lo:hi])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', nargs='+', required=True)
    ap.add_argument('--thresholds', type=float, nargs='+',
                    default=[0.01, 0.02, 0.03, 0.05, 0.07] +
                            [round(t, 2) for t in np.arange(0.1, 0.951, 0.05)])
    ap.add_argument('--min-sep-s', type=float, default=5.0)
    ap.add_argument('--limit', type=int, help='cap clips (smoke test)')
    args = ap.parse_args()

    cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_model.yaml'))['eval']
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    tol, min_sep = cfg['tolerance_s'] * SR, int(args.min_sep_s * SR)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split == 'dev'].to_numpy()[:args.limit]
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    eq_idx = bank.metadata.index[bank.metadata.split == 'dev'].to_numpy()[:args.limit]
    assert data.component_order == bank.component_order == 'ZNE'
    print(f'dev: {len(idx)} traces; eq dev: {len(eq_idx)} clips', flush=True)

    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name in args.weights:
        model = load(name).to(device).eval()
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
        rows += score(f'phasenet_{name}', 'pretrained', su, eq, args.thresholds, tol, min_sep)
        if not args.limit:
            save(rows)


if __name__ == '__main__':
    main()
