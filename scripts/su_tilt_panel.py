"""Before/after of SpectralTilt on real train traces (Marine item 3, 2026-10-07).

Usage:  python scripts/su_tilt_panel.py
Writes: docs/figures/aug_tilt.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from scipy.signal import stft, welch   # noqa: E402

from surfcat.pick import augment as A   # noqa: E402
from surfcat.pick.training_set import REPO, load_dataset   # noqa: E402

SR = 100
data = load_dataset(cache=None)
meta = data.metadata
tr = pd.read_csv(os.path.join(REPO, 'data', 'qc', 'train_snr', 'traces.csv')).set_index('trace_name')
pick = tr[(tr.split == 'train') & (tr.snr_db > 20) & tr.dom_hz.between(2.5, 4)].sample(3, random_state=1).index
cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
fig, axs = plt.subplots(3, 4, figsize=(15, 8), gridspec_kw=dict(width_ratios=[2, 2, 2, 1.2]), constrained_layout=True)
for r, name in enumerate(pick):
    i = int(np.flatnonzero(meta.trace_name.to_numpy() == name)[0])
    st = {'X': data.get_sample(i)}
    for s in [A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, noise_gap_s=10, deterministic=True)]:
        s(st)
    x, m = st['X']
    k = int(m[A.ARR].min())
    m.setdefault('_augs', ())
    st2 = {'X': (x.copy(), dict(m))}
    A.SpectralTilt(p=1.0, alpha=(1.5, 1.5), rng=np.random.default_rng(0))(st2)
    y = st2['X'][0]
    t = np.arange(x.shape[-1]) / SR
    for c, (z, lab) in enumerate([(x[0], 'original'), (y[0], 'tilt alpha 1.5')]):
        f, tt, S = stft(z, fs=SR, nperseg=128, noverlap=118, boundary=None)
        b = (f >= 1) & (f <= 20)
        axs[r, c].pcolormesh(tt, f[b], 10 * np.log10(np.abs(S[b]) ** 2 + 1e-10), shading='auto', cmap='magma', rasterized=True)
        axs[r, c].axvline(k / SR, color='#5cc2ad', ls='--', lw=.8)
        axs[r, c].set_title(f'{lab}  ({meta.station_code[i]} {meta.station_channel_code[i]}, {meta.source_volcano[i]})', fontsize=8, loc='left')
        axs[r, c].set_ylabel('Hz')
    axs[r, 2].plot(t, x[0] / np.abs(x[0]).max(), lw=.4, color='#8a96a0', label='original')
    axs[r, 2].plot(t, y[0] / np.abs(x[0]).max() - 1.2, lw=.4, color='#15202b', label='tilted')
    axs[r, 2].axvline(k / SR, color='#d0452f', lw=.8); axs[r, 2].set_yticks([])
    axs[r, 2].set_xlim(k / SR - 20, k / SR + 40); axs[r, 2].set_title('Z waveform, -20..+40 s (top original)', fontsize=8, loc='left')
    for z, col, lab in [(x[0], '#8a96a0', 'original'), (y[0], '#d0452f', 'tilted')]:
        f, p = welch(z[k:k + 1000], fs=SR, nperseg=256)
        axs[r, 3].semilogy(f, p, color=col, label=lab)
        f, p = welch(z[max(k - 3000, 0):k - 300], fs=SR, nperseg=256)
        axs[r, 3].semilogy(f, p, color=col, ls=':', lw=.8)
    axs[r, 3].set_xlim(1, 20); axs[r, 3].set_title('spectrum: 10 s after onset (solid), noise (dotted)', fontsize=8, loc='left')
axs[0, 3].legend(fontsize=7)
fig.suptitle('Spectral tilt: the su signal gets more high-frequency energy, same 1-20 Hz RMS after the onset; the noise before it is unchanged',
             fontsize=10, x=0.01, ha='left')
fig.savefig(os.path.join(REPO, 'docs', 'figures', 'aug_tilt.png'), dpi=110)
print('ok', list(pick))
