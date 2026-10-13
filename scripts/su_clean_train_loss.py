"""Underfit vs overfit check (Marine item 2, 2026-10-06).

The logged train loss is on augmented windows (eq overlays, eq-only windows,
stacks, noise), so it is not comparable with the dev loss (no augmentation).
This scores a run's kept checkpoint on train traces with the DEV pipeline
(fixed window, no augmentation) and on dev, same code path:
  clean train loss << dev loss  -> overfitting
  clean train loss ~= dev loss  -> no overfitting; capacity / optimisation limited

Usage: python scripts/su_clean_train_loss.py RUN [RUN ...]
Appends to data/qc/train_diag/clean_loss.csv (one row per run and ckpt).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from surfcat.pick import augment as A
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.train import RUNS, Windows, run_epoch
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'train_diag', 'clean_loss.csv')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
data = load_dataset(cache='full')
data.preload_waveforms()
meta = data.metadata
dev = meta.index[meta.split == 'dev'].to_numpy()
train = meta.index[meta.split == 'train'].to_numpy()
train = np.sort(np.random.default_rng(0).choice(train, 3000, replace=False))   # fixed subset, same for every run
rows = []
for run in sys.argv[1:]:
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    lab = os.path.join(RUNS, run, 'label_override.yaml')
    if os.path.exists(lab):
        aug['label'].update(A.load_config(lab)['label'])
    for ckpt in ['best', 'last']:
        model = SuSpecPicker.load(os.path.join(RUNS, run, ckpt)).cuda()
        r = dict(run=run, ckpt=ckpt)
        for name, idx in [('train_clean', train), ('dev', dev)]:
            dl = DataLoader(Windows(data, idx, A.build_pipeline(data, 'dev', aug, seed=0)),
                            batch_size=64, num_workers=12)
            r[name] = run_epoch(model, dl, 'cuda')[0]
        print(r, flush=True)
        rows.append(r)
old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
new = pd.DataFrame(rows)
pd.concat([old[~old.set_index(['run', 'ckpt']).index.isin(new.set_index(['run', 'ckpt']).index)] if len(old) else old, new]).to_csv(OUT, index=False)
