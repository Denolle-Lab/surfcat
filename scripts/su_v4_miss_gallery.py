"""One detailed figure per v4 miss (data/qc/v4_eval/misses.csv), plus spectral
features for every dev/test trace so misses can be compared with hits.

Figure rows (time = s from the su pick, -30..+60 s):
  a  Z raw (demeaned)               b  Z 1-20 Hz, N/E 1-20 Hz offset below if present
  c  Z spectrogram 0-50 Hz, full band (dashed = the model's 1-20 Hz band)
  d  the model's own input: log-power STFT of Z, 1-20 Hz, in the 120 s window it scored
  e  P before veto, P after veto, E; dotted = threshold 0.4

Spectral features (Z, signal = pick..pick+10 s, noise = pick-30..pick-3 s):
  f_peak_hz   frequency of max signal/noise power ratio
  frac_lt1, frac_1_20, frac_gt20   share of the signal's excess power (signal - noise)
                                   below 1 Hz, in 1-20 Hz, above 20 Hz
  snr_lt1_db, snr_gt20_db          band SNR outside the model's band

Out: data/qc/v4_eval/miss_gallery/<miss_type>/<n>_<snr>dB_<station>_<time>.png,
     data/qc/v4_eval/spectral_features.csv, ~/su_v4_miss_gallery.zip
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt, spectrogram, welch

sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_eq_like import clip_pe
from su_v4_eval import CKPT, OUT, RUN, THR, vet
from surfcat.pick.evaluate import RUNS, SR, other_arrivals
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import load_dataset

GAL = os.path.join(OUT, 'miss_gallery')
SOS = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')
ORDER = ['silent', 'weak', 'early', 'late', 'called_eq', 'low_snr']


def band_power(f, p, lo, hi):
    k = (f >= lo) & (f < hi)
    return p[k].sum()


def spectral(z, fi):
    s = z[int(fi):int(fi + 10 * SR)]
    n = z[max(int(fi - 30 * SR), 0):int(fi - 3 * SR)]
    n = n[n != 0]
    if not np.any(s) or len(n) < 5 * SR:
        return {}
    f, ps = welch(s - s.mean(), SR, nperseg=256)
    _, pn = welch(n - n.mean(), SR, nperseg=256)
    ex = np.clip(ps - pn, 0, None)
    tot = ex.sum() + 1e-30
    ratio = ps / (pn + 1e-30)
    k = f >= 0.5
    db = lambda lo, hi: 10 * np.log10(band_power(f, ps, lo, hi) / (band_power(f, pn, lo, hi) + 1e-30))
    return dict(f_peak_hz=f[k][np.argmax(ratio[k])],
                frac_lt1=band_power(f, ex, 0, 1) / tot, frac_1_20=band_power(f, ex, 1, 20) / tot,
                frac_gt20=band_power(f, ex, 20, 51) / tot,
                snr_lt1_db=db(0.1, 1), snr_1_20_db=db(1, 20), snr_gt20_db=db(20, 50))


def figure(model, x, md, r, path):
    fi = float(md['trace_first_arrival_sample'])
    pe = clip_pe(model, x, 'cuda')
    p = vet(pe)
    lo, hi = int(max(fi - 30 * SR, 0)), int(min(fi + 60 * SR, x.shape[-1]))
    t = (np.arange(lo, hi) - fi) / SR
    others = [(o - fi) / SR for o in other_arrivals(md['trace_other_arrival_samples']) if lo <= o < hi]

    fig, ax = plt.subplots(5, 1, figsize=(12, 11), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1.4, 1.4, 1.2, 0.9]))
    z = x[0] - x[0][x[0] != 0].mean() if np.any(x[0]) else x[0]
    ax[0].plot(t, z[lo:hi], 'k', lw=0.4)
    ax[0].set_ylabel('Z raw', fontsize=8)
    for c, (name, col) in enumerate([('Z', 'k'), ('N', 'tab:purple'), ('E', 'tab:orange')]):
        if not np.any(x[c]):
            continue
        y = sosfiltfilt(SOS, x[c])[lo:hi]
        ax[1].plot(t, y / (np.abs(y).max() + 1e-12) - 2.2 * c, color=col, lw=0.4)
        ax[1].text(t[0], -2.2 * c + 0.6, name, fontsize=8, color=col)
    ax[1].set_ylabel('1-20 Hz\n(each normalised)', fontsize=8)
    ax[1].set_yticks([])

    f, ts, S = spectrogram(z[lo:hi], SR, nperseg=128, noverlap=118)
    ax[2].pcolormesh(ts + t[0], f, 10 * np.log10(S + 1e-20), shading='auto', cmap='magma',
                     vmin=np.percentile(10 * np.log10(S + 1e-20), 5))
    for b in (1, 20):
        ax[2].axhline(b, color='c', ls='--', lw=0.8)
    ax[2].set_ylabel('Z full band\nHz', fontsize=8)

    w0 = int(min(max(fi - 60 * SR, 0), x.shape[-1] - 12000))       # the window scored with the pick at 60 s
    w = x[:, w0:w0 + 12000].astype(np.float64)
    w = (w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-10)
    with torch.no_grad():
        spec = model.spectrogram(torch.from_numpy(w[None]).float().to('cuda'))[0, 0].cpu().numpy()
    fr = np.fft.rfftfreq(model.n_fft, 1 / SR)[model.bins.cpu().numpy()]
    tt = (w0 + np.arange(spec.shape[1]) * model.hop - fi) / SR
    k = (tt >= t[0]) & (tt <= t[-1])
    ax[3].pcolormesh(tt[k], fr, spec[:, k], shading='auto', cmap='viridis')
    ax[3].set_ylabel('model input\nZ log power, Hz', fontsize=8)

    ax[4].plot(t, pe[0][lo:hi], color='tab:blue', lw=0.6, ls='--', label='P before veto')
    ax[4].plot(t, p[lo:hi], color='tab:blue', lw=1, label='P after veto')
    ax[4].plot(t, pe[1][lo:hi], color='tab:red', lw=0.8, label='E (earthquake)')
    ax[4].axhline(THR, color='gray', ls=':', lw=0.8)
    ax[4].set_ylim(0, 1)
    ax[4].legend(fontsize=7, loc='upper right', ncol=3)
    ax[4].set_ylabel('probability', fontsize=8)
    ax[4].set_xlabel('s from su pick')
    for a in ax:
        a.axvline(0, color='lime', lw=1)
        for o in others:
            a.axvline(o, color='lime', ls='--', lw=0.8)
        a.tick_params(labelsize=7)
    fig.suptitle(f"[{r.miss_type}] {r.station} {r.channel} ({r.n_comp}C)  {r.volcano}  {r.pick_time}  "
                 f"{r.split}\nSNR {r.snr_db:.1f} dB   station-volcano {r.dist_km:.1f} km   "
                 f"P peak near pick {r.peak:.2f}   max E {r.e_near:.2f}   pick quality {r.quality}   "
                 f"evid {r.evid}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to('cuda').eval()
    data = load_dataset(cache='full')
    meta = data.metadata
    pos = pd.Series(meta.index, index=meta.trace_name)
    t = pd.read_csv(os.path.join(OUT, 'traces.csv'))
    m = pd.read_csv(os.path.join(OUT, 'misses.csv'))

    feats = []
    for k, r in enumerate(t.itertuples()):
        x, md = data.get_sample(int(pos[r.trace_name]))
        feats.append(dict(trace_name=r.trace_name, **spectral(x[0], float(md['trace_first_arrival_sample']))))
        if k % 500 == 0:
            print('features', k, len(t), flush=True)
    pd.DataFrame(feats).to_csv(os.path.join(OUT, 'spectral_features.csv'), index=False)

    if os.path.isdir(GAL):
        shutil.rmtree(GAL)
    m['miss_type'] = pd.Categorical(m.miss_type, ORDER)
    m = m.sort_values(['miss_type', 'snr_db'], ascending=[True, False])
    for n, r in enumerate(m.itertuples()):
        d = os.path.join(GAL, r.miss_type)
        os.makedirs(d, exist_ok=True)
        x, md = data.get_sample(int(pos[r.trace_name]))
        name = f"{n:03d}_{r.snr_db:04.1f}dB_{r.station}_{str(r.pick_time)[:19].replace(':', '').replace(' ', 'T')}.png"
        figure(model, x, md, r, os.path.join(d, name))
        if n % 50 == 0:
            print('figures', n, len(m), flush=True)
    shutil.make_archive(os.path.expanduser('~/su_v4_miss_gallery'), 'zip', GAL)
    print('done', flush=True)


if __name__ == '__main__':
    main()
