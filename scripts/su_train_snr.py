"""SNR and frequency content of what the picker trains on (Marine item 3, 2026-10-06).

1. Raw traces, every split: SNR (1-20 Hz Z, 10 s after the pick over 3-30 s
   before it, same definition as su_v4_eval.py) and dominant frequency (peak of
   the 1-20 Hz Welch spectrum of the 10 s after the pick).
2. Augmented training windows: N draws through the real train pipeline
   (config/su_picker_augment.yaml + earthquake bank), with the SNR at the
   labelled onset and which augmentation steps changed the window.

Usage:  python scripts/su_train_snr.py [--n 4000] [--seed 0]
Writes: data/qc/train_snr/{traces,augmented}.csv and augmented_X.npy (the
        first 48 windows, for the gallery script su_train_aug_gallery.py)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.training_set import REPO, load_dataset

SR = 100
SOS = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')
OUT = os.path.join(REPO, 'data', 'qc', 'train_snr')
STEPS = ['EventStack', 'EqNegative', 'EqOverlay', 'RealNoise', 'BandwidthSim',
         'ComponentDropout', 'Gaps', 'PolarityGain']


def snr_db(z, f):
    if f < 0 or not np.any(z):
        return np.nan
    y = sosfiltfilt(SOS, z)
    s = y[int(f):int(f + 10 * SR)]
    n = y[max(int(f - 30 * SR), 0):max(int(f - 3 * SR), 0)]
    n = n[n != 0]
    if len(n) < 5 * SR or not np.any(s):
        return np.nan
    return 20 * np.log10(np.sqrt(np.mean(s ** 2)) / np.sqrt(np.mean(n ** 2)))


def dom_freq(z, f):
    if f < 0:
        return np.nan
    s = z[int(f):int(f + 10 * SR)]
    if len(s) < 5 * SR or not np.any(s):
        return np.nan
    fr, p = welch(s - s.mean(), fs=SR, nperseg=256)
    band = (fr >= 1) & (fr <= 20)
    return float(fr[band][np.argmax(p[band])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data = load_dataset(cache='full')
    data.preload_waveforms()
    meta = data.metadata

    rows = []
    for i in range(len(meta)):
        x, m = data.get_sample(i)
        f = m['trace_first_arrival_sample']
        rows.append(dict(trace_name=m['trace_name'], split=m['split'], volcano=m['source_volcano'],
                         era=m['source_era'], channel=m['station_channel_code'],
                         snr_db=snr_db(x[0], f), dom_hz=dom_freq(x[0], f)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'traces.csv'), index=False)
    print('traces', len(rows))

    cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bank_path = cfg['augment']['earthquake']['bank']
    bank = load_bank(bank_path if os.path.isabs(bank_path) else os.path.join(REPO, bank_path), cache='full')
    bank.preload_waveforms()
    pipe = A.build_pipeline(data, 'train', cfg, seed=args.seed, eq_bank=bank)
    train = meta.index[meta.split == 'train'].to_numpy()
    rng = np.random.default_rng(args.seed)
    aug_rows, keep = [], []
    for j in rng.choice(train, args.n, replace=True):
        state = {'X': data.get_sample(int(j))}
        fired, raw_snr = [], np.nan
        for step in pipe:
            name = type(step).__name__
            if name in STEPS:
                before = state['X'][0].copy()
            if name == 'Normalize':   # SNR is scale-free; take it before the tail
                x, m = state['X']
                on = m[A.ARR][(m[A.ARR] >= 0) & (m[A.ARR] < x.shape[-1])]
                onset = int(on.min()) if on.size else -1
            step(state)
            if name in STEPS:
                after = state['X'][0]
                if before.shape != after.shape or not np.array_equal(before, after):
                    fired.append(name)
            if name == 'OnsetWindow':
                x, m = state['X']
                on = m[A.ARR][(m[A.ARR] >= 0) & (m[A.ARR] < x.shape[-1])]
                if on.size:
                    raw_snr = snr_db(x[0], int(on.min()))
        x, m = state['X']
        aug_rows.append(dict(trace_name=meta.trace_name[j], onset=onset, noise_window=onset < 0,
                             snr_db=snr_db(x[0], onset), snr_before_db=raw_snr,
                             dom_hz=dom_freq(x[0], onset), steps='+'.join(fired),
                             eq_scale=m.get('_eq_scale', np.nan)))
        if len(keep) < 48:
            keep.append(np.stack([x[0], state['y'][0][0]] + ([state['y'][0][2]] if state['y'][0].shape[0] > 2 else [np.zeros_like(x[0])])))
    pd.DataFrame(aug_rows).to_csv(os.path.join(OUT, 'augmented.csv'), index=False)
    np.save(os.path.join(OUT, 'augmented_X.npy'), np.stack(keep).astype(np.float32))
    print('augmented', len(aug_rows))


if __name__ == '__main__':
    main()
