"""Spectral tilt explorer data for the dashboard (Marine item 3, 2026-10-07).

Three real train traces (high SNR, 2.5-4 Hz dominant), each run through the
real augment.SpectralTilt at alpha 0 (original), 0.5, 1.0, 1.5. Exports Z
-20..+40 s around the onset at 100 Hz, the blend mask, the model-view
spectrogram (n_fft 128, hop 10, 1-20 Hz, uint8 over a per-trace dB range) and
the Welch spectrum of 10 s after the onset and of the noise before it.
Writes tilt.json next to this script.
"""
import base64
import json
import os

import numpy as np
from scipy.signal import stft, welch

from surfcat.pick import augment as A
from surfcat.pick.training_set import load_dataset

H = os.path.dirname(os.path.abspath(__file__))
SR, PRE, POST = 100, 20, 40
NAMES = ['bucket4$739,:3,:60000', 'bucket0$100,:3,:60000', 'bucket5$396,:3,:60000']
ALPHAS = [0.0, 0.5, 1.0, 1.5]


def mask_of(x, k, ramp=100):
    from scipy.signal import sosfiltfilt
    z = sosfiltfilt(A._BAND, x[0].astype(float) - x[0].mean())
    env = np.sqrt(np.convolve(z ** 2, np.ones(SR) / SR, mode='same'))
    w = np.clip(1 - (A.noise_floor(x[0], k) / np.maximum(env, 1e-12)) ** 2, 0, 1)
    r = np.zeros(x.shape[-1]); a = max(k - ramp, 0)
    r[a:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k - a) / max(k - a, 1)); r[k:] = 1
    return w * r


data = load_dataset(cache=None)
meta = data.metadata
out = []
for name in NAMES:
    i = int(np.flatnonzero(meta.trace_name.to_numpy() == name)[0])
    # 120 s window with the onset at 50 s, so the explorer shows -20..+40 s around it
    full, m0 = data.get_sample(i)
    p0 = int(m0['trace_first_arrival_sample'])
    x = full[:, p0 - 50 * SR:p0 + 70 * SR].copy()
    k = 50 * SR
    m = {A.ARR: np.array([k]), '_augs': ()}
    a, b = max(k - PRE * SR, 0), min(k + POST * SR, x.shape[-1])
    versions = []
    for al in ALPHAS:
        if al == 0:
            y = x
        else:
            s2 = {'X': (x.copy(), dict(m))}
            A.SpectralTilt(p=1.0, alpha=(al, al), rng=np.random.default_rng(0))(s2)
            y = s2['X'][0]
        versions.append(y[0].astype(float))
    scale = np.abs(versions[0][a:b]).max()
    specs, lo, hi = [], None, None
    for z in versions:
        f, tt, S = stft(z, fs=SR, nperseg=128, noverlap=118, boundary=None)
        band = (f >= 1) & (f <= 20)
        db = 10 * np.log10(np.abs(S[band]) ** 2 + 1e-12)
        sel = (tt >= a / SR) & (tt <= b / SR)
        specs.append(db[:, sel])
    lo, hi = np.percentile(specs[0], 5), np.percentile(specs[0], 99.7)
    hi = max(hi, max(np.percentile(s, 99.7) for s in specs))
    enc = lambda s: base64.b64encode(np.clip((s - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8).tobytes()).decode()
    spec_post, spec_pre = [], None
    for z in versions:
        ff, p = welch(z[k:k + 10 * SR], fs=SR, nperseg=256)
        bb = (ff >= 1) & (ff <= 20)
        spec_post.append([round(float(v), 3) for v in 10 * np.log10(p[bb] + 1e-12)])
    ff2, p2 = welch(versions[0][max(k - 30 * SR, 0):k - 3 * SR], fs=SR, nperseg=256)
    spec_pre = [round(float(v), 3) for v in 10 * np.log10(p2[(ff2 >= 1) & (ff2 <= 20)] + 1e-12)]
    out.append(dict(name=f"{meta.station_network_code[i]}.{meta.station_code[i]} {meta.station_channel_code[i]}",
                    volcano=meta.source_volcano[i].replace('_', ' '), date=str(meta.trace_start_time[i])[:10],
                    onset_s=(k - a) / SR, n=b - a,
                    wave=[[round(float(v), 3) for v in z[a:b] / scale] for z in versions],
                    mask=[round(float(v), 3) for v in mask_of(x, k)[a:b]],
                    spec_shape=list(specs[0].shape), spec=[enc(s) for s in specs], spec_db=[round(float(lo), 1), round(float(hi), 1)],
                    freqs=[round(float(v), 3) for v in f[band]],
                    psd_f=[round(float(v), 3) for v in ff[bb]], psd_post=spec_post, psd_pre=spec_pre))
json.dump(dict(alphas=ALPHAS, pivot=4.0, traces=out), open(os.path.join(H, 'tilt.json'), 'w'), separators=(',', ':'))
print('tilt.json', os.path.getsize(os.path.join(H, 'tilt.json')) // 1024, 'KB')
