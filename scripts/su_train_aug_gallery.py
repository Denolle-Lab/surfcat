"""Real augmented training windows as the model sees them (Marine item 3).

Reads the first 48 windows saved by su_train_snr.py and draws, per window, the
std-normalised Z trace, the log-power spectrogram the model computes (n_fft
128, hop 10, 1-20 Hz) and the P target, titled with the augmentation steps
that changed it and the onset SNR.

Usage:  python scripts/su_train_aug_gallery.py
Writes: docs/figures/train_aug_gallery_{1..4}.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from scipy.signal import stft     # noqa: E402

REPO = os.path.expanduser('~/surfcat')
IN = os.path.join(REPO, 'data', 'qc', 'train_snr')
OUT = os.path.join(REPO, 'docs', 'figures')
SR = 100
X = np.load(os.path.join(IN, 'augmented_X.npy'))
meta = pd.read_csv(os.path.join(IN, 'augmented.csv')).iloc[:len(X)]
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
t = np.arange(X.shape[-1]) / SR
SHORT = {'EventStack': 'stack', 'EqNegative': 'eq-only', 'EqOverlay': 'eq overlay', 'RealNoise': 'real noise',
         'BandwidthSim': 'bandwidth', 'ComponentDropout': 'comp. dropout', 'Gaps': 'gaps', 'PolarityGain': None}

for page in range(4):
    fig, axs = plt.subplots(6, 4, figsize=(15, 11), gridspec_kw=dict(height_ratios=[1, 1.3] * 3), constrained_layout=True)
    for k in range(12):
        i = page * 12 + k
        r, c = 2 * (k // 4), k % 4
        z, p = X[i, 0], X[i, 1]
        a, b = axs[r, c], axs[r + 1, c]
        a.plot(t, z, lw=.4, color='#15202b')
        a.plot(t, p * np.abs(z).max(), lw=1.2, color='#2f62b8')
        if meta.onset[i] >= 0:
            a.axvline(meta.onset[i] / SR, color='#d0452f', lw=.8)
        steps = [SHORT.get(s, s) for s in str(meta.steps[i]).split('+') if s and s != 'nan' and SHORT.get(s, s)]
        snr = 'noise window' if meta.noise_window[i] else f'SNR {meta.snr_db[i]:.0f} dB, dom {meta.dom_hz[i]:.0f} Hz'
        a.set_title(f'#{i}  {snr}\n{", ".join(steps) or "no augmentation"}', fontsize=7.5, loc='left')
        a.set_xlim(0, t[-1]); a.set_yticks([]); a.set_xticklabels([])
        f, tt, S = stft(z, fs=SR, nperseg=128, noverlap=118, boundary=None)
        band = (f >= 1) & (f <= 20)
        b.pcolormesh(tt, f[band], 10 * np.log10(np.abs(S[band]) ** 2 + 1e-10), shading='auto', cmap='magma', rasterized=True)
        if meta.onset[i] >= 0:
            b.axvline(meta.onset[i] / SR, color='#5cc2ad', lw=.8, ls='--')
        b.set_xlim(0, t[-1]); b.set_ylabel('Hz' if c == 0 else '')
        b.set_xlabel('s' if r == 4 else '')
    fig.suptitle('Real training windows after augmentation (Z, std-normalised). Blue = P target, red line = labelled su onset; '
                 'spectrogram = what the model sees (1-20 Hz, 1.28 s STFT, 0.1 s step). Random gain + polarity flip apply to every window and are not listed.', fontsize=9, x=0.01, ha='left')
    fig.savefig(os.path.join(OUT, f'train_aug_gallery_{page + 1}.png'), dpi=110)
    plt.close(fig)
print('done')
