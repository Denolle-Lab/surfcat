"""Check whether v4 test/dev misses depend on where the stitching windows fall.

In every clip the su pick sits at 180 s, which is exactly the start of a 120 s
window on the default 60 s grid (0, 60, 120, 180, ...); that window's first
2 s are blanked, so the pick always lands on a window seam.  Rescore dev+test
with the grid shifted by 30 s (pick 30 s / 90 s into windows) and compare.
Out: data/qc/v4_eval/grid_check.csv (one row per trace, hit for each grid).
"""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_v4_eval import OUT, RUN, CKPT, THR, vet, TOL, MIN_SEP
from surfcat.pick.evaluate import RUNS, SR, other_arrivals, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import load_dataset

WIN, EDGE = 12000, 200


@torch.no_grad()
def pe_grid(model, x, offset_s):
    n = x.shape[-1]
    starts = sorted(set([0] + list(range(int(offset_s * SR), n - WIN + 1, 60 * SR)) + [n - WIN]))
    w = np.stack([x[:, s:s + WIN] for s in starts]).astype(np.float64)
    w = (w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-10)
    q = model(torch.from_numpy(w).float().cuda())[:, [0, 2]].cpu().numpy()
    pe = np.zeros((2, n))
    for s, qq in zip(starts, q):
        lo = 0 if s == 0 else EDGE
        hi = WIN if s + WIN >= n else WIN - EDGE
        pe[:, s + lo:s + hi] = np.maximum(pe[:, s + lo:s + hi], qq[:, lo:hi])
    return pe


def score(p, f):
    at = picks(p, THR, MIN_SEP); d = at - f; close = np.abs(d) <= TOL
    return bool(close.any()), (float(d[close][np.abs(d[close]).argmin()] / SR) if close.any() else np.nan)


model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).cuda().eval()
data = load_dataset(cache='full'); meta = data.metadata
idx = meta.index[meta.split.isin(['dev', 'test'])].to_numpy()
rows = []
for k, i in enumerate(idx):
    x, m = data.get_sample(int(i)); f = float(m['trace_first_arrival_sample'])
    r = dict(trace_name=m['trace_name'], split=m['split'])
    for off in (0, 30):
        pe = pe_grid(model, x, off); p = vet(pe)
        r[f'hit_{off}'], r[f'err_{off}'] = score(p, f)
        win = slice(int(f - TOL), int(f + TOL) + 1)
        r[f'peak_{off}'] = float(p[win].max())
    rows.append(r)
    if k % 500 == 0:
        print(k, flush=True)
g = pd.DataFrame(rows); g.to_csv(os.path.join(OUT, 'grid_check.csv'), index=False)
for s in ['dev', 'test']:
    h = g[g.split == s]
    print(s, 'recall grid0', round(h.hit_0.mean(), 4), 'grid30', round(h.hit_30.mean(), 4),
          'mae', round(h.err_0.abs().mean(), 3), round(h.err_30.abs().mean(), 3))
print(pd.crosstab(g.hit_0, g.hit_30))
