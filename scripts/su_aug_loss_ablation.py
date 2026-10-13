"""Why is the logged train loss above the dev loss? (Marine, 2026-10-07 item 1)

The logged train loss is on augmented windows, the dev loss on clean ones.
This scores a run's kept checkpoint (eval mode, no grad) on a fixed train
subset under several pipelines, so the gap can be split by augmentation:

  clean          dev pipeline on train traces (fixed window, no augmentation)
  window         train pipeline, every augmentation p = 0 (random window only)
  full           train pipeline as configured
  full_trainmode full, BatchNorm in train mode (batch statistics), as logged
  only_<step>    only that step on, at p = 1 (loss of a window it touched)
  drop_<step>    full minus that step

Per-window cross-entropy for `full` is also saved with the steps that changed
the window and the onset SNR, so the loss can be split by step and by SNR.

Usage:  python scripts/su_aug_loss_ablation.py RUN [RUN ...] [--n 3000] [--passes 2]
Writes: data/qc/aug_loss/conditions.csv, data/qc/aug_loss/windows_<run>.csv
"""
import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))
from su_train_snr import STEPS, snr_db   # noqa: E402

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.train import RUNS, reseed_worker
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'aug_loss')
# config switches per step: (path in cfg['augment'], key) -> p
SWITCH = {'EventStack': [('event_stack', 'p')],
          'EqNegative': [('earthquake', 'p_negative')],
          'EqOverlay': [('earthquake', 'p_overlay')],
          'RealNoise': [('real_noise', 'p')],
          'BandwidthSim': [('bandwidth', 'p')],
          'ComponentDropout': [('component_dropout', 'p')],
          'Gaps': [('gaps', 'p')],
          'PolarityGain': [('polarity_gain', 'p_flip')]}


class Tagged(Dataset):
    """Train-pipeline windows with the steps that changed them and the onset SNR."""

    def __init__(self, data, idx, pipeline):
        self.data, self.idx, self.pipeline = data, np.asarray(idx), pipeline

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        state = {'X': self.data.get_sample(int(self.idx[i]))}
        fired, onset = 0, -1
        for step in self.pipeline:
            name = type(step).__name__
            if name in STEPS:
                before = state['X'][0].copy()
            if name == 'Normalize':
                x, m = state['X']
                on = m[A.ARR][(m[A.ARR] >= 0) & (m[A.ARR] < x.shape[-1])]
                onset = int(on.min()) if on.size else -1
                snr = snr_db(x[0], onset)
            step(state)
            if name in STEPS:
                after = state['X'][0]
                if before.shape != after.shape or not np.array_equal(before, after):
                    fired |= 1 << STEPS.index(name)
        x, _ = state['X']
        return x, state['y'][0], np.int64(fired), np.float32(snr), np.int64(i)


def cfg_with(base, on=None, off=None, all_off=False):
    cfg = copy.deepcopy(base)
    a = cfg['augment']
    for step, sw in SWITCH.items():
        for blk, key in sw:
            if all_off or (on is not None and step != on) or step == off:
                a[blk][key] = 0.0
            if step == on:
                a[blk][key] = 1.0
    if all_off or (on is not None and on != 'PolarityGain'):
        a['polarity_gain']['gain_db'] = [0, 0]
    if on == 'PolarityGain':   # gain is a no-op after std normalise; flip is the step
        a['polarity_gain']['gain_db'] = [0, 0]
    return cfg


@torch.no_grad()
def score(model, data, idx, cfg, split, bank, seed, train_mode=False):
    m = copy.deepcopy(model)
    if train_mode:
        m.train()
        for mod in m.modules():   # keep batch statistics, never update running ones
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.momentum = 0.0
    else:
        m.eval()
    pipe = A.build_pipeline(data, split, cfg, seed=seed, eq_bank=bank)
    dl = DataLoader(Tagged(data, idx, pipe), batch_size=64, num_workers=12,
                    worker_init_fn=reseed_worker, shuffle=False)
    rows = []
    for x, y, fired, snr, i in dl:
        logits = m(x.cuda(), logits=True)
        ce = -(y.cuda() * F.log_softmax(logits, 1)).sum(1).mean(1)
        rows.append(pd.DataFrame(dict(i=i.numpy(), ce=ce.cpu().numpy(), fired=fired.numpy(),
                                      snr_db=snr.numpy())))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--passes', type=int, default=2, help='augmentation draws per condition')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data = load_dataset(cache='full')
    data.preload_waveforms()
    meta = data.metadata
    train = meta.index[meta.split == 'train'].to_numpy()
    train = np.sort(np.random.default_rng(0).choice(train, args.n, replace=False))
    dev = meta.index[meta.split == 'dev'].to_numpy()
    base = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bp = base['augment']['earthquake']['bank']
    bank = load_bank(bp if os.path.isabs(bp) else os.path.join(REPO, bp), cache='full')
    bank.preload_waveforms()

    cpath = os.path.join(OUT, 'conditions.csv')
    old = pd.read_csv(cpath) if os.path.exists(cpath) else pd.DataFrame()
    crow = []
    for run in args.runs:
        aug = copy.deepcopy(base)
        lab = os.path.join(RUNS, run, 'label_override.yaml')
        if os.path.exists(lab):
            aug['label'].update(A.load_config(lab)['label'])
        model = SuSpecPicker.load(os.path.join(RUNS, run, 'best')).cuda()
        conds = [('dev', 'dev', aug, dev, False), ('clean', 'dev', aug, train, False),
                 ('window', 'train', cfg_with(aug, all_off=True), train, False),
                 ('full', 'train', aug, train, False),
                 ('full_trainmode', 'train', aug, train, True)]
        conds += [(f'only_{s}', 'train', cfg_with(aug, on=s), train, False) for s in SWITCH]
        conds += [(f'drop_{s}', 'train', cfg_with(aug, off=s), train, False) for s in SWITCH]
        for name, split, cfg, idx, tm in conds:
            passes = 1 if split == 'dev' else args.passes
            df = pd.concat([score(model, data, idx, cfg, split, bank, seed=100 + k, train_mode=tm)
                            .assign(rep=k) for k in range(passes)], ignore_index=True)
            r = dict(run=run, condition=name, loss=df.ce.mean(), n=len(df),
                     sem=df.ce.std() / np.sqrt(len(df)))
            if name.startswith('only_'):
                bit = 1 << STEPS.index(name[5:])
                r['share_fired'] = float((df.fired & bit).astype(bool).mean())
            print(r, flush=True)
            crow.append(r)
            if name == 'full':
                df['trace_name'] = meta.trace_name.to_numpy()[idx[df.i]]
                for s in STEPS:
                    df[s] = (df.fired & (1 << STEPS.index(s))).astype(bool)
                df.drop(columns='fired').to_csv(os.path.join(OUT, f'windows_{run}.csv'), index=False)
        new = pd.DataFrame(crow)
        keep = old[~old.run.isin(new.run)] if len(old) else old
        pd.concat([keep, new]).to_csv(cpath, index=False)


if __name__ == '__main__':
    main()
