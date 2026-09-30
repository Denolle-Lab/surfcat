"""QA for the su picker augmentations: fire rates, onset spread, SNR, examples.

Runs the train pipeline on a sample of train traces and reports how often
each step fired, where the onset lands in the window, and the SNR before and
after real-noise injection.  The figure shows one trace through each step on
its own (p = 1), with the label underneath.

Usage:  python scripts/su_augment_gallery.py [--n 3000]
Writes: docs/figures/su_augment_gallery.png, docs/figures/su_augment_stats.png
"""
import argparse
import collections
import copy
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import seisbench.data as sbd                          # noqa: E402
from scipy.signal import butter, sosfiltfilt          # noqa: E402

from surfcat.pick import augment as A                 # noqa: E402
from surfcat.pick.training_set import load_dataset    # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=3000)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()

cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
d = load_dataset()                                    # minus QC drops
meta = d.metadata
train = meta.index[meta.split == 'train'].to_numpy()
rng = np.random.default_rng(args.seed)


def run(steps, i):
    x, m = d.get_sample(int(i))
    state = {'X': (x, m)}
    for s in steps:
        s(state)
    return state


# fire rates, onset positions, SNR change
pipe = A.build_pipeline(d, 'train', cfg, seed=args.seed)
noise_step = next(s for s in pipe if isinstance(s, A.RealNoise))
fired, pos, snr_before, snr_after = collections.Counter(), [], [], []
for i in rng.choice(train, args.n, replace=False):
    state = {'X': d.get_sample(int(i))}
    for s in pipe:
        if s is noise_step:
            x, m = state['X']
            on = m[A.ARR][(m[A.ARR] >= 0) & (m[A.ARR] < x.shape[-1])]
            pre = noise_step.snr_db_of(x[0], int(on.min())) if on.size else None
        s(state)
        if s is noise_step and 'real_noise' in state['X'][1][A.AUGS]:
            snr_before.append(pre)
            snr_after.append(noise_step.snr_db_of(state['X'][0][0], int(on.min())))
    m = state['X'][1]
    fired.update(set(m[A.AUGS]))              # samples, not events: Gaps can fire twice
    on = m[A.ARR][(m[A.ARR] >= 0) & (m[A.ARR] < 12000)]
    if on.size:
        pos.append(on.min() / 100)

print(f'{args.n} train samples')
for k, v in sorted(fired.items()):
    print(f'  {k:20s} {v / args.n:6.1%}')
print(f'  onset in window: {len(pos) / args.n:.1%}; position s: '
      f'min {min(pos):.1f}, median {np.median(pos):.1f}, max {max(pos):.1f}')
sa = [a for a in snr_after if a is not None]
print(f'  real noise: SNR before median {np.median(snr_before):.1f} dB, '
      f'after median {np.median(sa):.1f} dB (target range {cfg["augment"]["real_noise"]["snr_db"]})')

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
ax[0].bar(range(len(fired)), [v / args.n for v in fired.values()])
ax[0].set_xticks(range(len(fired)), list(fired), rotation=45, ha='right', fontsize=8)
ax[0].set_ylabel('share of samples')
ax[0].set_title('How often each step fired')
ax[1].hist(pos, bins=40)
ax[1].set_xlabel('first-arrival position in 120 s window (s)')
ax[1].set_title('Onset position')
ax[2].scatter(snr_before, [a if a is not None else np.nan for a in snr_after], s=4)
ax[2].plot([-5, 40], [-5, 40], 'k--', lw=0.8)
ax[2].set_xlabel('SNR before (dB)')
ax[2].set_ylabel('SNR after (dB)')
ax[2].set_title('Real-noise injection')
fig.tight_layout()
fig.savefig(os.path.join(REPO, 'docs', 'figures', 'su_augment_stats.png'), dpi=130)

# one example per step, forced on
three_c = meta.index[(meta.split == 'train') & (meta.trace_n_components == 3)
                     & (meta.trace_sampling_rate_native_hz == 100)].to_numpy()
i = int(rng.choice(three_c))
forced = copy.deepcopy(cfg)
w = forced['window']
base = [A.TagIndex(d), A.CollectArrivals()]
win = A.OnsetWindow(12000, 200, p_noise=0, deterministic=True)
noise = A.RealNoise(d, A.noise_bank(meta), p=1.0, snr_db=(0, 0), rng=rng)
cases = [
    ('clean window', base + [win]),
    ('noise window', base + [A.OnsetWindow(12000, 200, p_noise=1.0, rng=rng)]),
    ('event stack', base + [A.EventStack(d, train, p=1.0, rng=rng), win]),
    ('real noise, 0 dB', base + [A.KeepClip(noise), win, noise]),
    ('bandwidth 40 Hz', base + [win, A.BandwidthSim(p=1.0, rates=(40,), rng=rng)]),
    ('component dropout', base + [win, A.ComponentDropout(p=1.0)]),
    ('gaps', base + [win, A.Gaps(p=1.0, length_s=(5, 10), rng=rng)]),
]
sos = butter(4, [1, 20], 'bandpass', fs=100, output='sos')
fig, axes = plt.subplots(len(cases), 1, figsize=(11, 1.6 * len(cases)), sharex=True)
t = np.arange(12000) / 100
for axi, (name, steps) in zip(axes, cases):
    s = run(steps + [A.FirstArrivalLabeller(cfg['label']['sigma_s'])], i)
    x = s['X'][0]
    for c, col in zip(range(3), ['k', 'tab:blue', 'tab:orange']):
        if x[c].any():
            z = sosfiltfilt(sos, x[c].astype(float))
            axi.plot(t, z / (np.abs(z).max() + 1e-12) + 2 * (1 - c), col, lw=0.4)
    axi.fill_between(t, -3.2, -3.2 + 1.2 * s['y'][0][0], color='tab:red', alpha=0.6)
    axi.set_yticks([])
    axi.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=9)
axes[-1].set_xlabel('time in window (s); traces Z/N/E filtered 1-20 Hz for display; red = label')
fig.suptitle(f'Augmentations on trace {meta.trace_name_original[i]}', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(REPO, 'docs', 'figures', 'su_augment_gallery.png'), dpi=130)
print('wrote docs/figures/su_augment_gallery.png, su_augment_stats.png')
