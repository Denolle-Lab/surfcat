"""Who are the high-frequency su onsets the picker misses? (dev only, 2026-10-08)

For every dev trace: dominant frequency in 1-20 Hz (what the model sees) and in
1-45 Hz, the share of 1-45 Hz onset power above 20 Hz, onset SNR in 1-20 and
20-45 Hz, native sampling rate, station, distance to the summit, eq-like flag,
and hit/miss for the two v4 scratch baselines (seeds 0, 1) at their matched
operating points (data/qc/hf_eval/traces.csv). Onset window: 10 s after the
analyst pick on Z; noise: 30-3 s before it.

Writes data/qc/hf_diag/traces.csv and prints the summary tables.
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

from surfcat.pick.training_set import REPO, load_dataset

SR = 100
Q = os.path.join(REPO, 'data', 'qc')
OUT = os.path.join(Q, 'hf_diag')
B_LO = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')
B_HI = butter(4, [20, 45], 'bandpass', fs=SR, output='sos')


def snr(y, k):
    s, n = y[k:k + 10 * SR], y[max(k - 30 * SR, 0):max(k - 3 * SR, 0)]
    n = n[n != 0]
    if len(n) < 5 * SR or not np.any(s):
        return np.nan
    return 20 * np.log10(np.sqrt(np.mean(s ** 2)) / max(np.sqrt(np.mean(n ** 2)), 1e-30))


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_dataset(cache=None)
    meta = data.metadata
    hf = pd.read_csv(os.path.join(Q, 'hf_eval', 'traces.csv'))
    base = hf[hf.run.isin(['v4_scratch_eqclass_gaussian', 'v4s_s1'])].pivot(index='trace_name', columns='run', values='hit')
    base.columns = ['hit_s0' if c.startswith('v4_scratch') else 'hit_s1' for c in base.columns]
    v4 = pd.read_csv(os.path.join(Q, 'v4_eval', 'traces.csv'))[['trace_name', 'dist_km', 'quality']]
    eql = pd.read_csv(os.path.join(Q, 'eq_like', 'eq_like.csv'))[['trace_name', 'e_near', 'p_near', 'flag']].rename(columns={'flag': 'eq_like'})
    rows = []
    for i in np.flatnonzero(meta.split.to_numpy() == 'dev'):
        x, m = data.get_sample(int(i))
        z = x[0].astype(float) - x[0].mean()
        k = int(m['trace_first_arrival_sample'])
        seg = z[k:k + 10 * SR]
        f, p = welch(seg - seg.mean(), fs=SR, nperseg=256)
        b20, b45 = (f >= 1) & (f <= 20), (f >= 1) & (f <= 45)
        rows.append(dict(trace_name=m['trace_name'], volcano=m['source_volcano'], station=f"{m['station_network_code']}.{m['station_code']}",
                         channel=m['station_channel_code'], n_comp=int(m['trace_n_components']), native_hz=float(m['trace_sampling_rate_native_hz']),
                         dom20=float(f[b20][np.argmax(p[b20])]), dom45=float(f[b45][np.argmax(p[b45])]),
                         hi_share=float(p[(f > 20) & (f <= 45)].sum() / p[b45].sum()),
                         snr20=snr(sosfiltfilt(B_LO, z), k), snr45=snr(sosfiltfilt(B_HI, z), k)))
    d = pd.DataFrame(rows).merge(base, on='trace_name', how='left').merge(v4, on='trace_name', how='left').merge(eql, on='trace_name', how='left')
    d['band'] = pd.cut(d.dom20, [0, 4, 8, 12, 20.1], labels=['0-4', '4-8', '8-12', '12-20'])
    d['hit_any'] = d.hit_s0.astype(bool) | d.hit_s1.astype(bool)
    d['hit_both'] = d.hit_s0.astype(bool) & d.hit_s1.astype(bool)
    d.to_csv(os.path.join(OUT, 'traces.csv'), index=False)

    pd.set_option('display.width', 200)
    print('\n== by band (dom 1-20 Hz) ==')
    g = d.groupby('band', observed=True)
    print(pd.DataFrame(dict(n=g.size(), rec_s0=g.hit_s0.mean(), rec_s1=g.hit_s1.mean(), native100=g.native_hz.apply(lambda v: (v >= 100).mean()),
                            dom45_med=g.dom45.median(), dom45_gt20=g.dom45.apply(lambda v: (v > 20).mean()), hi_share_med=g.hi_share.median(),
                            snr20_med=g.snr20.median(), snr45_med=g.snr45.median(), dist_med=g.dist_km.median(), eq_like=g.eq_like.mean(),
                            e_near_med=g.e_near.median(), z_only=g.n_comp.apply(lambda v: (v == 1).mean()))).round(3).to_string())
    hfd = d[d.dom20 > 8]
    for lab, s in [('missed by both seeds', ~hfd.hit_any), ('hit by both', hfd.hit_both)]:
        x = hfd[s]
        print(f'\n== >8 Hz, {lab}: n {len(x)} ==')
        print('volcano', x.volcano.value_counts().to_dict())
        print('station', x.station.value_counts().head(8).to_dict())
        print('channel', x.channel.value_counts().to_dict(), 'native', x.native_hz.value_counts().to_dict())
        print(x[['dom45', 'hi_share', 'snr20', 'snr45', 'dist_km', 'e_near', 'p_near']].describe().loc[['50%', 'mean']].round(3).to_string())
        print('eq_like share', round(x.eq_like.mean(), 3), ' dom45>20', round((x.dom45 > 20).mean(), 3), ' z-only', round((x.n_comp == 1).mean(), 3))
    print('\n== recall by station, >8 Hz, stations with >=5 traces ==')
    s = hfd.groupby('station').agg(n=('hit_s0', 'size'), rec_s0=('hit_s0', 'mean'), rec_s1=('hit_s1', 'mean'), dist=('dist_km', 'median'), native=('native_hz', 'median'))
    print(s[s.n >= 5].sort_values('n', ascending=False).round(2).to_string())
    print('\n== >8 Hz recall by native rate ==')
    print(hfd.groupby('native_hz').agg(n=('hit_s0', 'size'), rec_s0=('hit_s0', 'mean'), rec_s1=('hit_s1', 'mean')).round(3).to_string())
    print('\n== all dev recall by distance (km to summit) ==')
    db = pd.cut(d.dist_km, [0, 2, 5, 10, 20, 100])
    print(d.groupby(db, observed=True).agg(n=('hit_s0', 'size'), rec_s0=('hit_s0', 'mean'), hf_share=('dom20', lambda v: (v > 8).mean())).round(3).to_string())


if __name__ == '__main__':
    main()
