"""Time-stretch explorer data for the dashboard (Marine item 4, 2026-10-07).

The same three real train traces as tilt_export.py, run through the real
augment.TimeStretch at s = 0.5, 0.7, 1 (original), 1.4, then StretchNoise
(+6 dB real same-station noise, fixed seed) exactly as in training. Exports Z
-20..+40 s around the (moved) onset at 100 Hz, the model-view spectrogram, the
Welch spectrum of the 10 s after the onset, and the dominant frequency and
5-95% energy duration of the 40 s after it. Also simulates what the stretch
does to the training mix by dominant frequency (data/qc/train_snr/traces.csv).
Writes stretch.json next to this script.
"""
import base64
import json
import os

import numpy as np
import pandas as pd
from scipy.signal import stft, welch

from surfcat.pick import augment as A
from surfcat.pick.training_set import load_dataset

H = os.path.dirname(os.path.abspath(__file__))
SR, PRE, POST = 100, 20, 40
NAMES = ['bucket4$739,:3,:60000', 'bucket0$100,:3,:60000', 'bucket5$396,:3,:60000']
FACTORS = [0.5, 0.7, 1.0, 1.4]


def duration(z, k, nz):
    """5-95% cumulative energy time (s) of the 40 s after k, noise power removed."""
    e = np.clip(z[k:k + POST * SR] ** 2 - nz ** 2, 0, None)
    c = np.cumsum(e) / max(e.sum(), 1e-30)
    return float((np.searchsorted(c, 0.95) - np.searchsorted(c, 0.05)) / SR)


data = load_dataset(cache=None)
meta = data.metadata
noise = A.RealNoise(data, A.noise_bank(meta), p=1.0, rng=np.random.default_rng(3))
out = []
for name in NAMES:
    i = int(np.flatnonzero(meta.trace_name.to_numpy() == name)[0])
    full, m0 = data.get_sample(i)
    versions, stats = [], []
    for s in FACTORS:
        m = dict(m0)
        m[A.ARR] = np.array([float(m0['trace_first_arrival_sample'])])
        m['_index'] = i
        m['_augs'] = ()
        st = {'X': (full.copy(), m)}
        if s != 1.0:
            A.TimeStretch(p=1.0, factor=(s, s), max_hz=1e9, min_snr_db=-1e9, rng=np.random.default_rng(0))(st)
        y, m = st['X']
        k = int(round(m[A.ARR][0]))
        x = y[:, k - 50 * SR:k + 70 * SR].copy()
        m[A.ARR] = np.array([50 * SR])
        noise.rng = np.random.default_rng(3)
        st = {'X': (x, m)}
        A.StretchNoise(noise, rise_db=6.0)(st)
        z = st['X'][0][0].astype(float)
        k = 50 * SR
        snr, dom = A.TimeStretch.onset_stats(z, k)
        stats.append(dict(s=s, dom=round(dom, 2), snr=round(snr, 1), dur=round(duration(A.sosfiltfilt(A._BAND, z - z.mean()), k, A.noise_floor(z, k)), 1)))
        versions.append(z)
    a, b = k - PRE * SR, k + POST * SR
    scale = np.abs(versions[2][a:b]).max()
    specs = []
    for z in versions:
        f, tt, S = stft(z, fs=SR, nperseg=128, noverlap=118, boundary=None)
        band = (f >= 1) & (f <= 20)
        db = 10 * np.log10(np.abs(S[band]) ** 2 + 1e-12)
        specs.append(db[:, (tt >= a / SR) & (tt <= b / SR)])
    lo = np.percentile(specs[2], 5)
    hi = max(np.percentile(s_, 99.7) for s_ in specs)
    enc = lambda s_: base64.b64encode(np.clip((s_ - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8).tobytes()).decode()
    psd = []
    for z in versions:
        ff, p = welch(z[k:k + 10 * SR], fs=SR, nperseg=256)
        bb = (ff >= 1) & (ff <= 20)
        psd.append([round(float(v), 3) for v in 10 * np.log10(p[bb] + 1e-12)])
    out.append(dict(name=f"{meta.station_network_code[i]}.{meta.station_code[i]} {meta.station_channel_code[i]}",
                    volcano=meta.source_volcano[i].replace('_', ' '), date=str(meta.trace_start_time[i])[:10],
                    onset_s=float(PRE), n=b - a, stats=stats,
                    wave=[[round(float(v), 3) for v in z[a:b] / scale] for z in versions],
                    spec_shape=list(specs[0].shape), spec=[enc(s_) for s_ in specs], spec_db=[round(float(lo), 1), round(float(hi), 1)],
                    freqs=[round(float(v), 3) for v in f[band]], psd_f=[round(float(v), 3) for v in ff[bb]], psd=psd))

# what p 0.5, s log-uniform [max(0.5, dom/20), 1.5], SNR >= 20 dB does to the onset-window mix
trc = pd.read_csv(os.path.expanduser('~/surfcat/data/qc/train_snr/traces.csv'))
trn = trc[(trc.split == 'train') & trc.dom_hz.notna()]
rng = np.random.default_rng(0)
rep = np.repeat(trn[['dom_hz', 'snr_db']].to_numpy(), 20, axis=0)
dom, snr = rep[:, 0], rep[:, 1]
fire = (rng.random(len(dom)) < 0.5) & (snr >= 20)
lo_ = np.maximum(0.5, dom / 20)
ok = fire & (lo_ <= 1.5)
s = np.exp(rng.uniform(np.log(np.minimum(lo_, 1.5)), np.log(1.5)))
new = np.where(ok, dom / s, dom)
edges = [0, 2, 4, 6, 8, 12, 20.01]
mix = dict(edges=['0-2', '2-4', '4-6', '6-8', '8-12', '12-20'],
           before=[round(float(v), 4) for v in np.histogram(dom, edges)[0] / len(dom)],
           after=[round(float(v), 4) for v in np.histogram(new, edges)[0] / len(dom)],
           stretched=round(float(ok.mean()), 3), compressed=round(float((ok & (s < 1)).mean()), 3),
           hf_before=round(float((dom > 8).mean()), 3), hf_after=round(float((new > 8).mean()), 3),
           vhf_before=round(float((dom > 12).mean()), 3), vhf_after=round(float((new > 12).mean()), 3))
json.dump(dict(factors=FACTORS, traces=out, mix=mix), open(os.path.join(H, 'stretch.json'), 'w'), separators=(',', ':'))
print('stretch.json', os.path.getsize(os.path.join(H, 'stretch.json')) // 1024, 'KB', mix)
for t in out:
    print(t['name'], t['stats'])
