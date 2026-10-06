"""Classify v4 misses (data/qc/v4_eval/traces.csv) by what the model did near the su pick.

  low_snr     Z 1-20 Hz SNR <= 6 dB (or no Z)
  called_eq   E class >= 0.5 within +-3 s of the pick
  early/late  P >= threshold peaks 2-10 s before / after the pick (timing outside the 2 s tolerance)
  weak        P peak within +-2 s in [0.2, threshold)
  silent      everything else (P < 0.2 near the pick)
Writes miss_type + offset_s back into data/qc/v4_eval/misses.csv.
"""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_eq_like import clip_pe
from su_v4_eval import OUT, RUN, CKPT, THR, vet
from surfcat.pick.evaluate import RUNS, SR, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import load_dataset

model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to('cuda').eval()
data = load_dataset(cache='full'); meta = data.metadata
t = pd.read_csv(os.path.join(OUT, 'traces.csv'))
m = t[~t.hit].copy()
pos = pd.Series(meta.index, index=meta.trace_name)
types, offs = [], []
for r in m.itertuples():
    x, md = data.get_sample(int(pos[r.trace_name]))
    pe = clip_pe(model, x, 'cuda'); p = vet(pe); f = float(md['trace_first_arrival_sample'])
    at = picks(p, THR, 5 * SR); d = (at - f) / SR
    near = d[(np.abs(d) > 2) & (np.abs(d) <= 10)]
    off = near[np.abs(near).argmin()] if len(near) else np.nan
    if not (r.snr_db > 6): ty = 'low_snr'
    elif r.e_near >= 0.5: ty = 'called_eq'
    elif len(near): ty = 'early' if off < 0 else 'late'
    elif r.peak >= 0.2: ty = 'weak'
    else: ty = 'silent'
    types.append(ty); offs.append(off)
m['miss_type'] = types; m['offset_s'] = offs
m.to_csv(os.path.join(OUT, 'misses.csv'), index=False)
print(pd.crosstab(m.miss_type, m.split, margins=True))
print(m.groupby('miss_type').offset_s.describe().round(1))
print(pd.crosstab([m.volcano], m.miss_type))
