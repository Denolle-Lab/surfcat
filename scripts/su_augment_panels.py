"""One before/after figure per su picker augmentation, for the dataset-prep page.

Every panel uses the same real train trace (3C, native 100 Hz, high SNR) so
the steps can be compared.  Each step is forced on (p = 1) with fixed
parameters; the ranges used in training are printed in the page, not here.

Usage:  python scripts/su_augment_panels.py [--out DIR]
Writes: <DIR, default docs/figures>/aug_<step>.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import seisbench.data as sbd                          # noqa: E402
import seisbench.generate as sbg                      # noqa: E402
from scipy.signal import butter, sosfiltfilt, welch   # noqa: E402

from surfcat.pick import augment as A                 # noqa: E402

REPO = os.path.expanduser('~/surfcat')
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(REPO, 'docs', 'figures'))
OUT = ap.parse_args().out
SR, WIN = 100, 12000
INK, NC, EC, LAB, SOFT, GRN, PUR = ('#15202b', '#1f6f8b', '#c58a12', '#d0452f', '#8a96a0',
                                    '#2f8f5b', '#6a4fc9')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 9, 'axes.titlelocation': 'left', 'savefig.dpi': 140,
                     'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
BP = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')
HP = butter(4, 1, 'highpass', fs=SR, output='sos')

cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
d = sbd.WaveformDataset(os.path.join(REPO, 'data', 'su_picker_v1'),
                        sampling_rate=100, component_order='ZNE')
meta = d.metadata
train = meta.index[meta.split == 'train'].to_numpy()
sigma = cfg['label']['sigma_s']
tw = np.arange(WIN) / SR


def bp(z, sos=BP):
    return sosfiltfilt(sos, z.astype(float))


def pick_trace():
    """Highest-SNR 3C native-100 Hz train trace with no other arrivals, from a sample."""
    cand = meta[(meta.split == 'train') & (meta.trace_n_components == 3)
                & (meta.trace_sampling_rate_native_hz == 100)
                & meta.trace_other_arrival_samples.isna()]
    rng = np.random.default_rng(3)
    best, best_snr = None, -np.inf
    for i in rng.choice(cand.index.to_numpy(), 300, replace=False):
        x, m = d.get_sample(int(i))
        if not all(x[c].std() > 0 for c in range(3)):
            continue
        f = bp(x[0])
        a = int(m['trace_first_arrival_sample'])
        s = f[a:a + 500].var() / max(f[a - 2000:a - 10].var(), 1e-24)
        if s > best_snr:
            best, best_snr = int(i), s
    return best


I = pick_trace()
print('trace', meta.trace_name_original[I], 'index', I)


def run(steps, i=I):
    state = {'X': d.get_sample(int(i))}
    for s in steps:
        s(state)
    return state


class FixedWindow:
    """Window with the first arrival at a chosen position (s) inside it."""

    def __init__(self, at_s):
        self.at = int(at_s * SR)

    def __call__(self, state):
        x, m = state['X']
        s0 = int(m['trace_first_arrival_sample']) - self.at
        state['X'] = (x[:, s0:s0 + WIN].copy(), m)
        m[A.ARR] = m[A.ARR] - s0
        m['_window_start'] = s0


def label(state):
    A.FirstArrivalLabeller(sigma)(state)
    return state['y'][0][0]


def traces(ax, x, t, title=None):
    for c, col, nm in zip(range(3), (INK, NC, EC), 'ZNE'):
        off = 2.2 * (1 - c)
        if x[c].any():
            z = bp(x[c])
            ax.plot(t, z / (np.abs(z).max() + 1e-12) + off, color=col, lw=0.45)
        else:
            ax.plot(t, np.zeros_like(t) + off, color=col, lw=1.2, ls=(0, (2, 2)))
            ax.text(t[len(t) // 2], off + 0.35, f'{nm} = 0', color=col, ha='center', fontsize=8)
        ax.text(t[0] - 0.012 * (t[-1] - t[0]), off, nm, color=col, ha='right', va='center',
                fontsize=8, fontweight='bold')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    if title:
        ax.set_title(title)


def lab_ax(ax, y, t, text='label'):
    ax.fill_between(t, 0, y, color=LAB, alpha=0.7, lw=0)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 1])
    ax.set_ylabel(text, rotation=0, ha='right', va='center', fontsize=8)


def wave(ax, z, t, col=INK, lw=0.4, lim=None):
    ax.plot(t, z / (lim or np.abs(z).max() + 1e-12), color=col, lw=lw)
    ax.set_yticks([])


def save(fig, name):
    fig.savefig(os.path.join(OUT, f'aug_{name}.png'))
    plt.close(fig)
    print('wrote', name)


x0, m0 = d.get_sample(I)
FIRST = int(m0['trace_first_arrival_sample'])
tclip = np.arange(x0.shape[-1]) / SR
z0 = bp(x0[0])
base = [A.TagIndex(d), A.CollectArrivals()]
win25 = FixedWindow(25)
s0 = run(base + [win25])['X'][0]

# 1. random window -------------------------------------------------------
rng = np.random.default_rng(1)
fig = plt.figure(figsize=(10, 5.4))
gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1, 0.45], hspace=0.6, wspace=0.12)
ax = fig.add_subplot(gs[0, :])
wave(ax, z0, tclip, lw=0.35)
ax.axvline(FIRST / SR, color=LAB, lw=1.5)
ax.text(FIRST / SR + 3, 1.05, 'pick · 180 s', color=LAB, fontsize=8)
cols = [NC, PUR, GRN]
wins = []
for k, col in enumerate(cols):
    s = run(base + [A.OnsetWindow(WIN, 200, p_noise=0, rng=rng)])
    st = s['X'][1]['_window_start'] / SR
    wins.append(s)
    ax.axvspan(st, st + 120, ymin=0.1 + 0.06 * k, ymax=0.9 - 0.06 * k, fc=col, alpha=0.15,
               ec=col, lw=1.2)
    ax.text(st + 2, -1.3 + 0.0 * k, f'{k + 1}', color=col, fontsize=9, fontweight='bold')
ax.set_xlim(0, 600)
ax.set_ylim(-1.45, 1.3)
ax.set_xlabel('stored 600 s clip (s)')
ax.set_title('Stored clip (Z): three random 120 s windows from three epochs')
for k, (s, col) in enumerate(zip(wins, cols)):
    a = fig.add_subplot(gs[1, k])
    wave(a, bp(s['X'][0][0]), tw, col=col, lw=0.35)
    on = s['X'][1][A.ARR][0] / SR
    a.axvline(on, color=LAB, lw=1)
    a.set_title(f'window {k + 1}: onset at {on:.0f} s', color=col)
    a.set_xlim(0, 120)
    a.tick_params(labelbottom=False)
    b = fig.add_subplot(gs[2, k], sharex=a)
    lab_ax(b, label(s), tw, text='label' if k == 0 else '')
    if k:
        b.set_yticks([])
    b.set_xlabel('time in window (s)')
save(fig, 'window')

# 2. noise window ---------------------------------------------------------
fig, axs = plt.subplots(3, 1, figsize=(10, 5.0),
                        gridspec_kw={'height_ratios': [1.1, 1.3, 0.4], 'hspace': 0.65})
ax = axs[0]
wave(ax, z0, tclip, lw=0.35)
ax.axvline(FIRST / SR, color=LAB, lw=1.5)
gap = cfg['window']['noise_gap_s']
end = FIRST / SR - gap
ax.axvspan(0, end, color=NC, alpha=0.07)
ax.axvspan(end, FIRST / SR, color=LAB, alpha=0.15)
ax.text(end / 2, 1.08, f'noise windows only from this span (0–{end:.0f} s)', color=NC,
        ha='center', fontsize=8)
ax.text(end - 2, -1.32, f'{gap:.0f} s buffer', color=LAB, ha='right', fontsize=8)
s = run(base + [A.OnsetWindow(WIN, 200, p_noise=1.0, rng=np.random.default_rng(4))])
st = s['X'][1]['_window_start'] / SR
ax.axvspan(st, st + 120, ymin=0.15, ymax=0.85, fc=NC, alpha=0.2, ec=NC, lw=1.5)
ax.set_xlim(0, 600)
ax.set_ylim(-1.45, 1.3)
ax.set_xlabel('stored 600 s clip (s)')
ax.set_title('Stored clip (Z): the part before the pick')
traces(axs[1], s['X'][0], tw, title=f'Cut window ({st:.0f}–{st + 120:.0f} s): no pick')
axs[1].set_xlim(0, 120)
lab_ax(axs[2], label(s), tw)
axs[2].text(60, 0.4, 'label all 0  ·  noise channel all 1', ha='center', color=LAB, fontsize=8)
axs[2].set_xlim(0, 120)
axs[2].set_xlabel('time in window (s)')
save(fig, 'noise_window')

# 3. event stack ----------------------------------------------------------
for seed in range(50):
    es = A.EventStack(d, train, p=1.0, delay_s=(40, 40), amp_ratio=(0.8, 0.8),
                      rng=np.random.default_rng(seed))
    s1 = run(base + [es])
    b = bp((s1['X'][0] - x0)[0])
    on_b = FIRST + 4000
    # a clean example: B has no unlabelled event before its own onset in the window
    if ('stack' in s1['X'][1][A.AUGS] and b.std() > 0
            and np.abs(b[FIRST - 2500:on_b - 100]).max() < 0.3 * np.abs(b[on_b:on_b + 1000]).max()):
        print('stack seed', seed)
        break
xs, ms = s1['X']
extra = xs - x0
st = {'X': (xs.copy(), ms)}
win25(st)
w0 = FIRST - 2500
xa, xb = x0[:, w0:w0 + WIN], extra[:, w0:w0 + WIN]
lim = np.abs(bp(st['X'][0][0])).max()
fig, axs = plt.subplots(4, 1, figsize=(10, 5.4), sharex=True,
                        gridspec_kw={'height_ratios': [1, 1, 1, 0.45], 'hspace': 0.5})
for a, sig, col, ttl in [(axs[0], xa, INK, 'A: original trace'),
                         (axs[1], xb, PUR, 'B: another train event, onset 40 s later, amplitude 0.8×'),
                         (axs[2], st['X'][0], INK, 'A + B: what the model sees')]:
    wave(a, bp(sig[0]), tw, col=col, lim=lim)
    a.set_ylim(-1.05, 1.05)
    a.set_title(ttl)
arr = st['X'][1][A.ARR] / SR
for a in axs[:3]:
    for v in arr:
        a.axvline(v, color=LAB, lw=0.8, alpha=0.6)
lab_ax(axs[3], label(st), tw)
axs[3].text(arr[0] + 1.5, 0.55, 'onset A', color=LAB, fontsize=8)
axs[3].text(arr[1] + 1.5, 0.55, 'onset B', color=LAB, fontsize=8)
axs[3].set_xlim(0, 120)
axs[3].set_xlabel('time in window (s)  ·  Z only, 1–20 Hz, all three on one scale')
save(fig, 'stack')

# 4. real noise -----------------------------------------------------------
meas = A.RealNoise(d, {}, p=0)
targets = [None, 10, 0, -5]
fig, axs = plt.subplots(len(targets), 2, figsize=(10, 5.6),
                        gridspec_kw={'width_ratios': [3, 1.2], 'hspace': 0.55, 'wspace': 0.04})
for r, tg in enumerate(targets):
    if tg is None:
        xw = s0
    else:
        rn = A.RealNoise(d, A.noise_bank(meta), p=1.0, snr_db=(tg, tg),
                         rng=np.random.default_rng(7))
        xw = run(base + [A.KeepClip(rn), win25, rn])['X'][0]
    snr = meas.snr_db_of(xw[0], 2500)
    zz = bp(xw[0])
    for c, sl in enumerate([slice(None), slice(2000, 3500)]):
        a = axs[r, c]
        wave(a, zz[sl], tw[sl], lw=0.4 if c == 0 else 0.6, lim=np.abs(zz).max())
        a.axvline(25, color=LAB, lw=0.8)
        a.set_ylim(-1.05, 1.05)
        if r < len(targets) - 1:
            a.set_xticklabels([])
    name = 'original' if tg is None else f'target {tg} dB'
    axs[r, 0].set_title(f'{name}  ·  measured SNR {snr:.1f} dB',
                        color=INK if tg is None else NC)
axs[0, 1].set_title('zoom 20–35 s')
axs[-1, 0].set_xlabel('time in window (s)  ·  Z, 1–20 Hz')
axs[-1, 1].set_xlabel('s')
save(fig, 'real_noise')

# 5. bandwidth -------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={'wspace': 0.2})
out = {100: s0}
for r_ in (50, 40):
    out[r_] = run(base + [win25, A.BandwidthSim(p=1.0, rates=(r_,),
                                                rng=np.random.default_rng(0))])['X'][0]
cols = {100: INK, 50: NC, 40: LAB}
sl = slice(2480, 2680)
for r_, xw in out.items():
    zz = bp(xw[0], HP)
    axs[0].plot(tw[sl], zz[sl], color=cols[r_], lw=1.0 if r_ == 100 else 0.9,
                label='original 100 Hz' if r_ == 100 else f'down to {r_} Hz and back to 100')
    f, p = welch(xw[0].astype(float), fs=SR, nperseg=1024)
    axs[1].semilogy(f, p, color=cols[r_], lw=1)
top = axs[1].get_ylim()[1]
for ny, col in [(25, NC), (20, LAB)]:
    axs[1].axvline(ny, color=col, ls='--', lw=0.8)
    axs[1].text(ny + 0.6, top * 0.2, f'{ny} Hz', color=col, fontsize=8)
axs[0].set_title('2 s around the onset (Z, 1 Hz highpass)')
axs[0].set_xlabel('time in window (s)')
axs[0].set_yticks([])
axs[0].legend(fontsize=7, frameon=False, loc='lower left')
axs[1].set_title('Power spectrum: everything above 25 / 20 Hz removed')
axs[1].set_xlabel('frequency (Hz)')
axs[1].set_xlim(0, 50)
axs[1].set_yticks([])
axs[1].minorticks_off()
save(fig, 'bandwidth')

# 6. component dropout -----------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True, gridspec_kw={'wspace': 0.1})
traces(axs[0], s0, tw, title='Before: Z N E')
traces(axs[1], run(base + [win25, A.ComponentDropout(p=1.0)])['X'][0], tw,
       title='After: Z only, like a vertical-only station')
for a in axs:
    a.axvline(25, color=LAB, lw=0.8)
    a.set_xlim(-3, 120)
    a.set_xlabel('time in window (s)')
save(fig, 'dropout')

# 7. gaps ------------------------------------------------------------------
for seed in range(500):
    sg = run(base + [win25, A.Gaps(p=1.0, length_s=(4, 9), rng=np.random.default_rng(seed))])
    if sg['X'][1][A.AUGS].count('gap') == 2:
        break
xg = sg['X'][0]
zero = np.r_[False, ~np.any(xg != 0, axis=0), False]
edges = np.flatnonzero(np.diff(zero.astype(int)))
fig, axs = plt.subplots(3, 1, figsize=(10, 4.4), sharex=True,
                        gridspec_kw={'height_ratios': [1, 1, 0.4], 'hspace': 0.5})
for a, xw, ttl in [(axs[0], s0, 'Before'), (axs[1], xg, 'After: two segments zeroed on all three components')]:
    wave(a, bp(xw[0], HP), tw)
    a.set_title(ttl)
    a.axvspan(23, 27, color=GRN, alpha=0.15)
for a0, a1 in zip(edges[::2] / SR, edges[1::2] / SR):
    axs[1].axvspan(a0, a1, color=EC, alpha=0.3)
    axs[1].text((a0 + a1) / 2, 1.08, f'gap {a1 - a0:.1f} s', color=EC, ha='center', fontsize=8)
axs[1].text(27.5, -1.2, 'onset ±2 s: never gapped', color=GRN, fontsize=8)
axs[1].set_ylim(-1.35, 1.35)
lab_ax(axs[2], label(sg), tw)
axs[2].set_xlim(0, 120)
axs[2].set_xlabel('time in window (s)  ·  Z, 1 Hz highpass')
save(fig, 'gaps')


# 8. polarity + gain -------------------------------------------------------
class Gain:
    def __init__(self, g):
        self.g = g

    def __call__(self, state):
        x, m = state['X']
        state['X'] = (x * self.g, m)


norm = sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type='std')
variants = [('original', 1), ('polarity flip (×−1); grey = original', -1), ('gain −20 dB (×0.1)', 0.1),
            ('gain +20 dB (×10)', 10)]
sl = slice(2450, 2900)
fig, axs = plt.subplots(len(variants), 2, figsize=(10, 5.0), sharex=True,
                        gridspec_kw={'hspace': 0.6, 'wspace': 0.1})
raw_lim = 10 * np.abs(bp(s0[0], HP)[sl]).max()
for r, (nm, g) in enumerate(variants):
    s = run(base + [win25, Gain(g)])
    axs[r, 0].plot(tw[sl], bp(s['X'][0][0], HP)[sl], color=INK, lw=0.7)
    axs[r, 0].set_ylim(-raw_lim, raw_lim)
    norm(s)
    zn = bp(s['X'][0][0], HP)[sl]
    if g < 0:
        axs[r, 0].plot(tw[sl], bp(s0[0], HP)[sl], color=SOFT,
                       lw=0.6, alpha=0.6, zorder=0)
        axs[r, 1].plot(tw[sl], -zn, color=SOFT, lw=0.8, alpha=0.6, zorder=0)
    axs[r, 1].plot(tw[sl], zn, color=NC, lw=0.7)
    axs[r, 0].set_title(nm)
    for a in axs[r]:
        a.set_yticks([])
        a.axvline(25, color=LAB, lw=0.8)
fig.text(0.125, 0.96, 'Raw amplitude, all on one scale', fontsize=10, fontweight='bold')
fig.text(0.53, 0.96, 'After normalising: what the model sees', fontsize=10,
         fontweight='bold', color=NC)
axs[-1, 0].set_xlabel('time in window (s)')
axs[-1, 1].set_xlabel('time in window (s)')
save(fig, 'polarity_gain')

# 9. normalise + label -----------------------------------------------------
s = run(base + [win25])
norm(s)
A.FirstArrivalLabeller(sigma)(s)
yp, yn = s['y'][0]
sl = slice(2000, 3200)
fig, axs = plt.subplots(2, 1, figsize=(10, 3.8), sharex=True,
                        gridspec_kw={'height_ratios': [1, 0.9], 'hspace': 0.35})
zz = s['X'][0][0]
axs[0].plot(tw[sl], zz[sl], color=INK, lw=0.6)
axs[0].axvspan(24.5, 25.5, color=LAB, alpha=0.1)
axs[0].axvline(25, color=LAB, lw=1)
axs[0].text(24.4, 0.8 * np.abs(zz[sl]).max(), 'analyst pick, whole seconds only ',
            color=LAB, fontsize=8, ha='right')
axs[0].set_yticks([])
axs[0].set_title('Normalised Z (mean 0, std 1), 12 s around the onset')
axs[1].fill_between(tw[sl], 0, yp[sl], color=LAB, alpha=0.7, lw=0, label='P (first arrival)')
axs[1].plot(tw[sl], yn[sl], color=SOFT, lw=1.3, label='noise = 1 − P')
axs[1].annotate('', xy=(25 + sigma, 0.607), xytext=(25, 0.607),
                arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8))
axs[1].text(25 + sigma + 0.2, 0.57, f'σ = {sigma} s', fontsize=8)
axs[1].set_ylim(0, 1.1)
axs[1].set_yticks([0, 0.5, 1])
axs[1].legend(fontsize=8, frameon=False, loc='center right')
axs[1].set_xlabel('time in window (s)')
axs[1].set_title('The model’s two output channels')
save(fig, 'label')
