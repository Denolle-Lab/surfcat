"""Find su picks that sit later than the energy onset, and plot each one.

On the 1-20 Hz Z trace, a 0.5 s RMS envelope is divided by the noise level
(median envelope 60-15 s before the pick).  Walking back from the pick while
the envelope stays >= --thr x noise gives the estimated onset; `lead` is how
many seconds that is before the pick.  Picks are whole seconds, so up to ~1 s
of lead is rounding; --min-lead (default 2 s) keeps only leads beyond that.

Two look-alikes are separated, not called late:
  gap   zero-filled samples near the pick (flat data makes the noise level
        meaningless)
  coda  the envelope is not quiet in the 10 s before the estimated onset,
        i.e. the pick sits on the tail of an earlier signal

Usage:  python scripts/su_late_picks.py [--thr 3] [--min-lead 2] [--max-lead 20]
Writes: data/qc/late_picks/late_picks.csv (every trace, with its class)
        data/qc/late_picks/<class>/<lead>s_<split>_<trace>.png per candidate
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

REPO = os.path.expanduser('~/surfcat')
ap = argparse.ArgumentParser()
ap.add_argument('--thr', type=float, default=3.0)
ap.add_argument('--min-lead', type=float, default=2.0)
ap.add_argument('--max-lead', type=float, default=20.0)
ap.add_argument('--out', default=os.path.join(REPO, 'data', 'qc', 'late_picks'))
args = ap.parse_args()
SR = 100
INK, LAB, ONS, SOFT = '#15202b', '#d0452f', '#1f6f8b', '#8a96a0'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 110,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})

d = sbd.WaveformDataset(os.path.join(REPO, 'data', 'su_picker_v1'),
                        sampling_rate=100, component_order='ZNE')
meta = d.metadata


def zero_run(z, n=10):
    """True if z has n or more consecutive exact zeros."""
    run = np.convolve((z == 0).astype(int), np.ones(n, int), 'valid')
    return bool((run >= n).any())


def measure(x, on):
    f = sosfiltfilt(A._BP_1_20, x[0].astype(float))
    n = int(0.5 * SR)
    env = np.sqrt(np.convolve(f ** 2, np.ones(n) / n, 'same'))
    out = dict(lead=np.nan, post=np.nan, quiet=np.nan, cls='flat')
    if x[0].std() == 0:
        return f, env, np.nan, out
    if zero_run(x[0, on - 70 * SR:on + 10 * SR]):
        out['cls'] = 'gap'
    noise = float(np.median(env[on - 60 * SR:on - 15 * SR]))
    if noise <= 0:
        out['cls'] = 'gap'
        return f, env, noise, out
    r = env / noise
    k = on
    while k > on - 30 * SR and r[k] >= args.thr:
        k -= 1
    lead = (on - k) / SR
    out.update(lead=lead, post=float(r[on:on + 10 * SR].max()),
               quiet=float(np.median(r[max(k - 10 * SR, 0):k])))
    if out['cls'] == 'gap':
        return f, env, noise, out
    if lead < args.min_lead:
        out['cls'] = 'ok'
    elif lead > args.max_lead or out['quiet'] > 1.5:
        out['cls'] = 'coda'
    else:
        out['cls'] = 'late'
    return f, env, noise, out


def plot(i, x, f, env, noise, o, path):
    on = int(meta.trace_first_arrival_sample[i])
    t = (np.arange(x.shape[-1]) - on) / SR
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), gridspec_kw={'hspace': 0.55,
                                                                'height_ratios': [1, 1.3, 0.8]})
    s = (t >= -60) & (t <= 40)
    axs[0].plot(t[s], f[s], lw=0.4, color=INK)
    axs[0].set_xlim(-60, 40)
    axs[0].set_title('Z, 1–20 Hz, pick se −60 se +40 s')
    z = (t >= -15) & (t <= 6)
    lim = np.abs(f[z]).max()
    for c, name in enumerate('ZNE'):
        if x[c].std() == 0:
            continue
        g = sosfiltfilt(A._BP_1_20, x[c].astype(float))
        axs[1].plot(t[z], g[z] / lim - 2.2 * c, lw=0.5, color=INK)
        axs[1].text(-14.8, 0.6 - 2.2 * c, name, fontsize=8, color=SOFT)
    axs[1].set_yticks([])
    axs[1].set_xlim(-15, 6)
    axs[1].set_title('Zoom: Z, N, E (1–20 Hz, ek hi scale)')
    axs[2].semilogy(t[z], np.maximum(env[z] / noise, 1e-2), lw=0.8, color=INK)
    axs[2].axhline(args.thr, color=SOFT, ls=':', lw=0.8)
    axs[2].set_xlim(-15, 6)
    axs[2].set_title(f'Envelope / noise (0.5 s RMS) · dotted = {args.thr:g}×')
    axs[2].set_xlabel('su pick se time (s)')
    for a in axs:
        a.axvline(0, color=LAB, lw=1)
        if np.isfinite(o['lead']):
            a.axvline(-o['lead'], color=ONS, lw=1, ls='--')
    m = meta.loc[i]
    fig.suptitle(f"{m.trace_name_original} · {m.split} · {m.source_volcano} · evid {m.source_evid}\n"
                 f"laal = su pick ({m.trace_first_arrival_phase}, q {m.trace_pick_quality}) · "
                 f"neela = energy onset, {o['lead']:.1f} s pehle · post peak {o['post']:.0f}× noise",
                 x=0.06, ha='left', fontsize=9)
    fig.savefig(path)
    plt.close(fig)


rows = []
for i in meta.index:
    x, _ = d.get_sample(int(i))
    on = int(meta.trace_first_arrival_sample[i])
    f, env, noise, o = measure(x, on)
    rows.append(dict(index=int(i), **o))
    if o['cls'] in ('late', 'coda') and np.isfinite(o['lead']) and o['lead'] >= args.min_lead:
        sub = os.path.join(args.out, o['cls'])
        os.makedirs(sub, exist_ok=True)
        name = os.path.splitext(meta.trace_name_original[i])[0]
        plot(i, x, f, env, noise, o,
             os.path.join(sub, f"{o['lead']:05.1f}s_{meta.split[i]}_{name}.png"))

r = pd.DataFrame(rows).set_index('index')
r = meta[['trace_name_original', 'split', 'source_evid', 'source_volcano',
          'trace_pick_quality']].join(r)
os.makedirs(args.out, exist_ok=True)
r.sort_values('lead', ascending=False).to_csv(os.path.join(args.out, 'late_picks.csv'))
print(r.cls.value_counts().to_string())
print(r[r.cls == 'late'].split.value_counts().to_string())
print('wrote', args.out)
