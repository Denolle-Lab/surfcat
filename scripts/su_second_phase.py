"""Plot the su traces where analysts picked a second phase that the dataset drops.

The dataset keeps only the earliest pick per (event, station) as the first
arrival (training_set.build_metadata).  Any later pick of the same event at the
same station, almost always an S after the P, is discarded.  This script finds
those discarded picks, matches them to the stored traces (one per instrument
band) and plots each one with both picks marked.

Traces on the QC exclude list (late picks) are plotted too and flagged in the
file name and the csv, so nothing is hidden.

Usage:  python scripts/su_second_phase.py
Writes: data/qc/second_phase/second_phase.csv (one row per trace x discarded pick)
        data/qc/second_phase/lag_hist.png
        data/qc/second_phase/plots/<lag>s_<first><second>_<split>_<trace>.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy.signal import sosfiltfilt, spectrogram     # noqa: E402

from surfcat.pick import augment as A                 # noqa: E402
from surfcat.pick.split import read_su_picks          # noqa: E402
from surfcat.pick.training_set import EXCLUDE, load_dataset  # noqa: E402

REPO = os.path.expanduser('~/surfcat')
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(REPO, 'data', 'qc', 'second_phase'))
args = ap.parse_args()
SR = 100
INK, FIRST, SECOND, SOFT = '#15202b', '#d0452f', '#1f6f8b', '#8a96a0'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 110,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})

# Discarded picks: every pick after the earliest one of its (event, station).
sp = read_su_picks().sort_values('pick_time')
first = sp.drop_duplicates(['orid', 'net', 'sta'])
later = sp[sp.duplicated(['orid', 'net', 'sta'], keep='first')]
later = later.merge(first[['orid', 'net', 'sta', 'pick_time', 'iphase']],
                    on=['orid', 'net', 'sta'], suffixes=('', '_first'))
later['lag_s'] = (later.pick_time - later.pick_time_first).dt.total_seconds()

d = load_dataset(exclude=None)
meta = d.metadata
excluded = set(pd.read_csv(EXCLUDE).trace_name_original)
m = meta.reset_index().rename(columns={'source_id': 'orid', 'station_network_code': 'net',
                                       'station_code': 'sta'})
hits = m.merge(later[['orid', 'net', 'sta', 'iphase', 'iphase_first', 'quality',
                      'seedchan', 'pick_time', 'lag_s']], on=['orid', 'net', 'sta'])
hits['excluded_late_pick'] = hits.trace_name_original.isin(excluded)
print(f'{len(later)} discarded picks; {len(hits)} trace x pick rows on '
      f'{hits.trace_name_original.nunique()} traces')


def plot(r, x, path):
    on = int(r.trace_first_arrival_sample)
    t = (np.arange(x.shape[-1]) - on) / SR
    z = sosfiltfilt(A._BP_1_20, x[0].astype(float))
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={
        'hspace': 0.55, 'height_ratios': [1, 1.4, 1]})

    s = (t >= -30) & (t <= 60)
    axs[0].plot(t[s], z[s], lw=0.4, color=INK)
    axs[0].set_xlim(-30, 60)
    axs[0].set_title('Z, 1–20 Hz, −30 to +60 s around the first pick')

    w0, w1 = -10, max(15, r.lag_s + 10)
    w = (t >= w0) & (t <= w1)
    for c, name in enumerate('ZNE'):
        if x[c].std() == 0:
            axs[1].text(w0 + 0.2, 0.6 - 2.2 * c, f'{name} (missing)', fontsize=8, color=SOFT)
            continue
        g = sosfiltfilt(A._BP_1_20, x[c].astype(float))
        axs[1].plot(t[w], g[w] / (np.abs(g[w]).max() or 1) - 2.2 * c, lw=0.5, color=INK)
        axs[1].text(w0 + 0.2, 0.6 - 2.2 * c, name, fontsize=8, color=SOFT)
    axs[1].set_yticks([])
    axs[1].set_ylim(-5.6, 1.2)
    axs[1].set_xlim(w0, w1)
    axs[1].set_title('Zoom: Z, N, E (1–20 Hz, each trace normalised to its own peak)')

    f, ts, S = spectrogram(x[0].astype(float), fs=SR, nperseg=256, noverlap=236)
    ts = ts - on / SR
    k = (f >= 0.5) & (f <= 25)
    c = (ts >= -30) & (ts <= 60)
    axs[2].pcolormesh(ts[c], f[k], 10 * np.log10(S[np.ix_(k, c)] + 1e-12),
                      shading='auto', cmap='magma')
    axs[2].set_ylabel('Hz')
    axs[2].set_xlim(-30, 60)
    axs[2].set_title('Z spectrogram (raw counts, dB)')
    axs[2].set_xlabel('time from first pick (s)')

    for a in axs:
        a.axvline(0, color=FIRST, lw=1)
        a.axvline(r.lag_s, color=SECOND, lw=1, ls='--')
    flag = ' · ON LATE-PICK EXCLUDE LIST' if r.excluded_late_pick else ''
    fig.suptitle(f'{r.trace_name_original} · {r.split} · {r.source_volcano} · '
                 f'evid {r.source_evid}{flag}\n'
                 f'red = first pick, kept ({r.iphase_first}, q {r.trace_pick_quality}) · '
                 f'blue dashed = discarded pick ({r.iphase}, q {r.quality}, {r.seedchan}), '
                 f'+{r.lag_s:g} s · picks are whole seconds',
                 x=0.06, ha='left', fontsize=9)
    fig.savefig(path)
    plt.close(fig)


plots = os.path.join(args.out, 'plots')
os.makedirs(plots, exist_ok=True)
for r in hits.itertuples():
    x, _ = d.get_sample(int(r.index))
    name = os.path.splitext(r.trace_name_original)[0]
    tag = '_EXCL' if r.excluded_late_pick else ''
    plot(r, x, os.path.join(plots, f'{r.lag_s:04.0f}s_{r.iphase_first}{r.iphase}_'
                                   f'{r.split}_{name}{tag}.png'))

fig, ax = plt.subplots(figsize=(6, 3))
ax.hist(hits.drop_duplicates(['orid', 'net', 'sta']).lag_s,
        bins=np.arange(-0.5, hits.lag_s.max() + 1.5, 1), color=INK)
ax.set_xlabel('discarded pick − first pick (s)')
ax.set_ylabel('picks')
ax.set_title('Lag of the discarded second pick (one per event-station)')
fig.savefig(os.path.join(args.out, 'lag_hist.png'))

hits.drop(columns='index').to_csv(os.path.join(args.out, 'second_phase.csv'), index=False)
print(pd.crosstab(hits.iphase_first, hits.iphase).to_string())
print(hits.split.value_counts().to_string())
print('wrote', args.out)
