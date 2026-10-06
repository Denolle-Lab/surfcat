"""Locked v4 picker (v4_eqclass_gaussian/best, P thr 0.4, E veto 0.5, both
chosen on dev) on dev + the sealed test, with per-trace SNR, station and
station-volcano distance, plus waveform pages of every missed su pick.

su events have no origin location (su_picks.txt, ComCat has none), so
"distance" is station -> volcano summit for the event's volcano.

SNR (dB) on Z, 1-20 Hz: 20 log10(rms[pick, pick+10 s] / rms[pick-30 s, pick-3 s]).
Picks are whole seconds, hence the 3 s gap before the noise window ends.

Groups: test (official), test_time (2023+), test_volcano (Mt Hood <2023),
Newberry dev and Newberry test (= Newberry 2023+), dev.

Out: data/qc/v4_eval/{traces.csv, eq_dev.csv, summary.csv, misses/*.png, summary_*.png}
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_eq_like import clip_pe
from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, bootstrap, other_arrivals, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.split import VOLCANO_STATIONS
from surfcat.pick.training_set import REPO, load_dataset

RUN, CKPT, THR, VETO = 'v4_eqclass_gaussian', 'best', 0.4, 0.5
TOL, MIN_SEP = 2 * SR, 5 * SR
OUT = os.path.join(REPO, 'data', 'qc', 'v4_eval')
SOS = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')


def vet(pe):
    e = maximum_filter1d(pe[1], size=6 * SR + 1)
    return np.where(e >= VETO, 0.0, pe[0])


def snr_db(z, f):
    if not np.any(z):
        return np.nan
    y = sosfiltfilt(SOS, z)
    s = y[int(f):int(f + 10 * SR)]
    n = y[max(int(f - 30 * SR), 0):int(f - 3 * SR)]
    n = n[n != 0]
    if len(n) < 5 * SR or not np.any(s):
        return np.nan
    return 20 * np.log10(np.sqrt(np.mean(s ** 2)) / np.sqrt(np.mean(n ** 2)))


def distances():
    v = pd.read_csv(VOLCANO_STATIONS)
    return {(r.Volcano_Name, r.Network, r.Station): r.Distance_from_volc for r in v.itertuples()}, \
        v.sort_values('Distance_from_volc').drop_duplicates(['Network', 'Station']) \
         .set_index(['Network', 'Station']).Distance_from_volc.to_dict()


def summary(t):
    h = t[t.hit]
    return dict(recall=t.hit.mean(), mae_s=h.error_s.abs().mean(),
                pre_fp_per_hr=t.pre_fp.sum() / (t.pre_s.sum() / 3600))


def plot_miss(ax, x, m, p, e, r):
    f = float(m['trace_first_arrival_sample'])
    lo, hi = int(max(f - 30 * SR, 0)), int(min(f + 60 * SR, x.shape[-1]))
    t = (np.arange(lo, hi) - f) / SR
    z = sosfiltfilt(SOS, x[0])[lo:hi] if np.any(x[0]) else x[0][lo:hi]
    ax.plot(t, z / (np.abs(z).max() + 1e-12), 'k', lw=0.4)
    ax.plot(t, p[lo:hi] - 2.2, color='tab:blue', lw=0.8, label='P (veto)')
    ax.plot(t, e[lo:hi] - 2.2, color='tab:red', lw=0.8, label='E')
    ax.axhline(THR - 2.2, color='tab:blue', ls=':', lw=0.6)
    ax.axvline(0, color='tab:green', lw=0.8)
    for o in other_arrivals(m['trace_other_arrival_samples']):
        if lo <= o < hi:
            ax.axvline((o - f) / SR, color='tab:green', ls='--', lw=0.6)
    ax.set_ylim(-2.4, 1.1)
    ax.set_yticks([])
    ax.set_title(f"{r.station} {r.channel} {r.volcano} {str(r.pick_time)[:16]}\n"
                 f"SNR {r.snr_db:.1f} dB  d {r.dist_km:.0f} km  peakP {r.peak:.2f}  "
                 f"maxE {r.e_near:.2f}  q {r.quality}", fontsize=7)
    ax.tick_params(labelsize=6)


def main():
    os.makedirs(os.path.join(OUT, 'misses'), exist_ok=True)
    dev = 'cuda'
    model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to(dev).eval()
    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split.isin(['dev', 'test'])].to_numpy()
    dvolc, dnear = distances()

    rows, miss_cache = [], {}
    for k, i in enumerate(idx):
        x, m = data.get_sample(int(i))
        pe = clip_pe(model, x, dev)
        p = vet(pe)
        at = picks(p, THR, MIN_SEP)
        f = float(m['trace_first_arrival_sample'])
        arr = np.concatenate([[f], other_arrivals(m['trace_other_arrival_samples'])])
        near_any = np.array([np.abs(arr - a).min() <= TOL for a in at], dtype=bool)
        d = at - f
        close = np.abs(d) <= TOL
        win = slice(max(int(f - TOL), 0), int(f + TOL) + 1)
        net, sta, vol = m['station_network_code'], m['station_code'], m['source_volcano']
        r = dict(trace_name=m['trace_name'], trace_name_original=m['trace_name_original'],
                 source_id=m['source_id'], evid=m['source_evid'], split=m['split'],
                 era=m['source_era'], volcano=vol, station=f'{net}.{sta}',
                 channel=m['station_channel_code'], n_comp=int(m['trace_n_components']),
                 quality=m['trace_pick_quality'], pick_time=m['trace_first_arrival_time'],
                 dist_km=dvolc.get((vol, net, sta), dnear.get((net, sta), np.nan)),
                 snr_db=snr_db(x[0], f), hit=bool(close.any()),
                 error_s=float(d[close][np.abs(d[close]).argmin()] / SR) if close.any() else np.nan,
                 peak=float(p[win].max()), peak_raw=float(pe[0][win].max()),
                 e_near=float(pe[1][max(int(f - 3 * SR), 0):int(f + 3 * SR)].max()),
                 vetoed=bool(pe[0][win].max() >= THR and p[win].max() < THR),
                 pre_fp=int(((~near_any) & (at < f - TOL)).sum()), pre_s=max(f - TOL, 0) / SR,
                 n_picks=len(at))
        rows.append(r)
        if not r['hit']:
            miss_cache[len(rows) - 1] = (x, m, p.astype(np.float32), pe[1].astype(np.float32))
        if k % 200 == 0:
            print(k, len(idx), flush=True)
    t = pd.DataFrame(rows)
    t['group_test_time'] = (t.split == 'test') & (t.era == '2023-')
    t.to_csv(os.path.join(OUT, 'traces.csv'), index=False)

    # earthquake false-pick rate on the eq bank dev split (no test split exists)
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    er = []
    for i in bank.metadata.index[bank.metadata.split == 'dev']:
        x, m = bank.get_sample(int(i))
        at = picks(vet(clip_pe(model, x, dev)), THR, MIN_SEP)
        er.append(dict(trace_name=m['trace_name'], any_pick=len(at) > 0))
    e = pd.DataFrame(er)
    e.to_csv(os.path.join(OUT, 'eq_dev.csv'), index=False)

    groups = {
        'test (official)': t.split == 'test',
        'test 2023+': t.group_test_time,
        'test Mt Hood <2023': (t.split == 'test') & (t.era != '2023-'),
        'Newberry test (2023+)': (t.split == 'test') & (t.volcano == 'Newberry'),
        'Newberry dev': (t.split == 'dev') & (t.volcano == 'Newberry'),
        'dev': t.split == 'dev',
    }
    srows = []
    for g, mask in groups.items():
        s = t[mask]
        pt, ci = summary(s), bootstrap(s, summary, n=1000)
        srows.append(dict(group=g, n_traces=len(s), n_events=s.source_id.nunique(),
                          **{k: v for k, v in pt.items()},
                          **{f'{k}_lo': ci[k][0] for k in pt}, **{f'{k}_hi': ci[k][1] for k in pt}))
    srows.append(dict(group='eq bank dev (eq_fp)', n_traces=len(e), recall=np.nan,
                      eq_fp=e.any_pick.mean()))
    sm = pd.DataFrame(srows)
    sm.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    print(sm.round(3).to_string(), flush=True)

    # waveform pages of every miss, lowest SNR first, 12 per page
    for split in ['dev', 'test']:
        mi = [j for j in miss_cache if t.loc[j, 'split'] == split]
        mi.sort(key=lambda j: (np.nan_to_num(t.loc[j, 'snr_db'], nan=-99)))
        for pg in range(0, len(mi), 12):
            fig, axs = plt.subplots(4, 3, figsize=(15, 11))
            for ax, j in zip(axs.flat, mi[pg:pg + 12]):
                plot_miss(ax, *miss_cache[j], t.loc[j])
            for ax in axs.flat[len(mi[pg:pg + 12]):]:
                ax.axis('off')
            axs.flat[0].legend(fontsize=6, loc='upper left')
            fig.supxlabel('s from su pick (green; dashed = other su picks). Z 1-20 Hz; P/E probs below, dotted = thr')
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, 'misses', f'{split}_p{pg // 12 + 1:02d}.png'), dpi=90)
            plt.close(fig)


if __name__ == '__main__':
    main()
