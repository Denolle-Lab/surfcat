"""Replot the late-pick QC candidates in several frequency bands, with a spectrogram.

Reads data/qc/late_picks/late_picks.csv (from su_late_picks.py) and, for every
trace of the chosen classes, plots the Z trace raw and in four bands, the
three components in one band, and the Z spectrogram.  Red = su pick, blue
dashed = energy onset estimated by su_late_picks.py (1-20 Hz envelope).

Usage:  python scripts/su_late_picks_bands.py [--classes late coda]
Writes: data/qc/late_picks_bands/<class>/<lead>s_<split>_<trace>.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import seisbench.data as sbd                          # noqa: E402
from scipy.signal import butter, sosfiltfilt, spectrogram  # noqa: E402

REPO = os.path.expanduser('~/surfcat')
ap = argparse.ArgumentParser()
ap.add_argument('--classes', nargs='+', default=['late'])
ap.add_argument('--out', default=os.path.join(REPO, 'data', 'qc', 'late_picks_bands'))
args = ap.parse_args()
SR = 100
T0, T1 = -10, 20
T0_LONG = -20       # for leads > 10 s, so the onset stays in view
BANDS = [(0.5, 1), (1, 3), (3, 8), (8, 20)]
SOS = {b: butter(4, b, 'bandpass', fs=SR, output='sos') for b in BANDS}
INK, LAB, ONS, SOFT = '#15202b', '#d0452f', '#1f6f8b', '#8a96a0'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 110,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})

d = sbd.WaveformDataset(os.path.join(REPO, 'data', 'su_picker_v1'),
                        sampling_rate=100, component_order='ZNE')
meta = d.metadata
qc = pd.read_csv(os.path.join(REPO, 'data', 'qc', 'late_picks', 'late_picks.csv'), index_col=0)
qc = qc[qc.cls.isin(args.classes) & (qc.lead >= 2)]
assert (meta.trace_name_original[qc.index] == qc.trace_name_original).all()


def trace_row(ax, t, y, title, s):
    ax.plot(t[s], y[s], lw=0.4, color=INK)
    ax.set_xlim(T0, T1)
    ax.set_yticks([])
    ax.set_title(title)


def plot(i, x, o, path):
    on = int(meta.trace_first_arrival_sample[i])
    t = (np.arange(x.shape[-1]) - on) / SR
    s = (t >= T0) & (t <= T1)
    fig, axs = plt.subplots(7, 1, figsize=(10, 12), gridspec_kw={
        'hspace': 0.7, 'height_ratios': [1, 1, 1, 1, 1, 1.4, 1.4]})

    z = x[0].astype(float)
    trace_row(axs[0], t, z - z.mean(), 'Z, raw counts (demeaned)', s)
    for k, b in enumerate(BANDS, 1):
        trace_row(axs[k], t, sosfiltfilt(SOS[b], z), f'Z, {b[0]:g}–{b[1]:g} Hz', s)

    ax = axs[5]
    for c, name in enumerate('ZNE'):
        if x[c].std() == 0:
            ax.text(T0 + 0.5, 0.6 - 2.2 * c, f'{name} (missing)', fontsize=8, color=SOFT)
            continue
        g = sosfiltfilt(SOS[(1, 3)], x[c].astype(float))
        ax.plot(t[s], g[s] / (np.abs(g[s]).max() or 1) - 2.2 * c, lw=0.4, color=INK)
        ax.text(T0 + 0.5, 0.6 - 2.2 * c, name, fontsize=8, color=SOFT)
    ax.set_ylim(-5.6, 1.2)
    ax.set_yticks([])
    ax.set_xlim(T0, T1)
    ax.set_title('Z, N, E, 1–3 Hz (each normalised to its own peak)')

    f, ts, S = spectrogram(z, fs=SR, nperseg=256, noverlap=236)
    ts = ts - on / SR
    kf, kt = (f >= 0.5) & (f <= 25), (ts >= T0) & (ts <= T1)
    axs[6].pcolormesh(ts[kt], f[kf], 10 * np.log10(S[np.ix_(kf, kt)] + 1e-12),
                      shading='auto', cmap='magma')
    axs[6].set_xlim(T0, T1)
    axs[6].set_ylabel('Hz')
    axs[6].set_title('Z spectrogram (raw counts, dB)')
    axs[6].set_xlabel('time from su pick (s)')

    for a in axs:
        a.axvline(0, color=LAB, lw=1)
        a.axvline(-o.lead, color=ONS, lw=1, ls='--')
    m = meta.loc[i]
    fig.suptitle(f'{m.trace_name_original} · {m.split} · {m.source_volcano} · '
                 f'evid {m.source_evid} · class {o.cls}\n'
                 f'red = su pick ({m.trace_first_arrival_phase}, q {m.trace_pick_quality}) · '
                 f'blue dashed = estimated energy onset, {o.lead:.1f} s earlier '
                 f'(1–20 Hz envelope) · picks are whole seconds',
                 x=0.06, ha='left', fontsize=9)
    fig.savefig(path)
    plt.close(fig)


for i, o in qc.iterrows():
    x, _ = d.get_sample(int(i))
    T0 = T0_LONG if o.lead > 10 else -10
    sub = os.path.join(args.out, o.cls)
    os.makedirs(sub, exist_ok=True)
    name = os.path.splitext(o.trace_name_original)[0]
    plot(i, x, o, os.path.join(sub, f'{o.lead:05.1f}s_{o.split}_{name}.png'))
print(qc.cls.value_counts().to_string())
print('wrote', args.out)
