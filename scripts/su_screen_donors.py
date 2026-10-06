"""Screen event_stack donors and plot some that the screen drops.

Computes augment.donor_features() for every train trace (cached in the
dataset dir, as build_pipeline() would), applies the config thresholds, and
draws five random rejected donors for the dataset-prep page.

Usage:  python scripts/su_screen_donors.py [--n 5] [--seed 0]
Writes: docs/figures/aug_stack_rejected.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import seisbench.data as sbd                          # noqa: E402
from scipy.signal import sosfiltfilt                  # noqa: E402

from surfcat.pick import augment as A                 # noqa: E402
from surfcat.pick.training_set import load_dataset    # noqa: E402

REPO = os.path.expanduser('~/surfcat')
ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=5)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
SR = 100
INK, LAB = '#15202b', '#d0452f'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 140,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})

cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
scr = cfg['augment']['event_stack']['donor_screen']
d = load_dataset()                                    # minus QC drops
meta = d.metadata
train = meta.index[meta.split == 'train'].to_numpy()
cache = os.path.join(str(d.path), scr['cache'])
keep = A.clean_donors(d, train, scr['burst'], scr['rel_amp'], cache)
f = pd.read_csv(cache, index_col='index').loc[train]
bad = f.drop(keep)
print(f'{len(train)} train traces, {len(keep)} kept as donors, {len(bad)} dropped '
      f'({len(bad) / len(train):.1%}); flat/empty: {(~np.isfinite(bad.burst)).sum()}')

sel = bad[np.isfinite(bad.burst)].sample(args.n, random_state=args.seed)
fig, axs = plt.subplots(args.n, 1, figsize=(10, 1.5 * args.n + 0.4), sharex=True,
                        gridspec_kw={'hspace': 0.6})
for a, (i, row) in zip(axs, sel.iterrows()):
    x, m = d.get_sample(int(i))
    on = int(m['trace_first_arrival_sample'])
    z = sosfiltfilt(A._BP_1_20, x[0].astype(float))
    t = (np.arange(len(z)) - on) / SR
    a.axvspan(-118, -2, color='#c58a12', alpha=0.08, lw=0)
    a.plot(t, z, lw=0.4, color=INK)
    a.axvline(0, color=LAB, lw=0.9)
    lim = 1.3 * max(np.abs(z[on - SR:on + 30 * SR]).max(), np.abs(z[on - 118 * SR:on - 2 * SR]).max())
    a.set_ylim(-lim, lim)
    a.set_yticks([])
    a.set_title(f'{meta.trace_name_original[i]}  ·  burst {row.burst:.1f}×  ·  '
                f'{row.rel_amp:.2f}× the onset peak', fontsize=8)
axs[-1].set_xlim(-125, 35)
axs[-1].set_xlabel('time from su pick (s)  ·  Z only, 1–20 Hz  ·  shaded = 118–2 s before the pick, '
                   'which lands in the window when stacked  ·  red = su pick')
out = os.path.join(REPO, 'docs', 'figures', 'aug_stack_rejected.png')
fig.savefig(out)
print('wrote', out)
