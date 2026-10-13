"""What the data at Mt Rainier looks like vs what augmentation feeds the picker
(Marine, 2026-10-12: design augmentation for the Mt Rainier use case).

Natural, per trace (every volcano, every split, cleaned dataset):
  snr_rn       onset SNR as RealNoise defines it (2-10 Hz Z, excess power in
               the 5 s after the pick over the 20 s before), so it is on the
               same scale as the real_noise snr_db range
  n_comp, native_hz, gap_fraction, channel band
  other_su_120 another su arrival within 120 s of the pick (what EventStack fakes)
  eq_120       a ComCat earthquake whose predicted P at the station falls
               within -30..+90 s of the pick (EqOverlay's placement range) and
               that passes a crude visibility rule M >= 2 log10(d / 10 km)
               (0 inside 10 km, 2 at 100 km, 3 at 316 km); vp 6 km/s
Plus the background earthquake rate at Rainier stations: visible ComCat P
arrivals per hour, so the chance a random 120 s noise window holds one.

Augmented: N windows through the real train pipeline, Rainier train traces
only, with the same quantities measured on the window and the steps that fired.

Usage:  python scripts/su_rainier_stats.py [--n 3000]
Out:    data/qc/rainier_stats/{traces.csv, augmented.csv, eq_rate.csv}
"""
import argparse
import os

import numpy as np
import pandas as pd

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.training_set import REPO, load_dataset

SR = 100
OUT = os.path.join(REPO, 'data', 'qc', 'rainier_stats')
CFG = os.path.join(REPO, 'config', 'su_picker_augment.yaml')
VP = 6.0
RAINIER = (46.8528, -121.7604)


def visible(mag, d_km):
    return mag >= 2 * np.log10(np.maximum(d_km, 10.0) / 10.0)


def snr_rn(z, onset):
    rn = A.RealNoise.__new__(A.RealNoise)
    rn.sos = A.butter(4, [2, 10], 'bandpass', fs=SR, output='sos')
    return rn.snr_db_of(z, int(onset))


def eq_arrivals(cat, sta_xy):
    """Predicted P epoch seconds of visible catalog events at one station."""
    la1, lo1, la2, lo2 = map(np.radians, (sta_xy[0], sta_xy[1], cat.lat.to_numpy(), cat.lon.to_numpy()))
    d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2
                                       + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
    hyp = np.hypot(d, cat.depth_km.clip(lower=0))
    ok = visible(cat.mag.to_numpy(), hyp)
    return (cat.t.to_numpy() + hyp / VP)[ok], cat.mag.to_numpy()[ok], hyp[ok]


def natural(data, cat, coords):
    m = data.metadata
    rows, cache = [], {}
    for i in m.index:
        r = m.loc[i]
        key = (r.station_network_code, r.station_code)
        if key not in cache:
            c = coords.get(key)
            cache[key] = eq_arrivals(cat, c) if c else (np.array([]),) * 3
        tp, mag, dist = cache[key]
        x, _ = data.get_sample(int(i))
        f = float(r.trace_first_arrival_sample)
        t0 = pd.Timestamp(r.trace_start_time).timestamp()
        tf = t0 + f / SR
        other = np.asarray(A._other_arrivals(r.trace_other_arrival_samples), dtype=float)
        sel = (tp >= tf - 30) & (tp <= tf + 90)
        ch = str(r.station_channel_code)[:1]
        rows.append(dict(trace_name=r.trace_name, split=r.split, volcano=r.source_volcano, era=r.source_era,
                         net=key[0], sta=key[1], band={'E': 'EH', 'H': 'HH', 'B': 'BH'}.get(ch, ch),
                         n_comp=int(r.trace_n_components), native_hz=float(r.trace_sampling_rate_native_hz),
                         gap_fraction=float(r.trace_gap_fraction), snr_rn=snr_rn(x[0], f),
                         other_su_120=bool((np.abs(other - f) <= 120 * SR).any()) if other.size else False,
                         eq_120=bool(sel.any()), eq_120_max_mag=float(mag[sel].max()) if sel.any() else np.nan,
                         eq_120_min_km=float(dist[sel].min()) if sel.any() else np.nan,
                         known_station=key in coords))
    return pd.DataFrame(rows)


def eq_rate(cat, coords, stations):
    """Visible P arrivals per hour at each station, over the catalog span."""
    hours = (cat.t.max() - cat.t.min()) / 3600
    out = []
    for key in stations:
        if key not in coords:
            continue
        tp, mag, dist = eq_arrivals(cat, coords[key])
        out.append(dict(net=key[0], sta=key[1], per_hour=len(tp) / hours,
                        p_window_120=1 - np.exp(-len(tp) / hours * 120 / 3600),
                        local_25km_per_hour=(dist <= 25).sum() / hours))
    return pd.DataFrame(out)


def augmented(data, bank, n, seed, cfg_path=CFG):
    cfg = A.load_config(cfg_path)
    pipe = A.build_pipeline(data, 'train', cfg, seed=seed, eq_bank=bank)
    pipe = [s for s in pipe if s.__class__.__name__ not in ('Normalize', 'FirstArrivalLabeller', 'ChangeDtype')]
    m = data.metadata
    idx = m.index[(m.split == 'train') & (m.source_volcano == 'Mt_Rainier')].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for i in rng.choice(idx, n):
        state = {'X': data.get_sample(int(i))}
        for step in pipe:
            step(state)
        x, md = state['X']
        augs = md.get(A.AUGS, ())
        on = md[A.ARR][(md[A.ARR] >= 0) & (md[A.ARR] < x.shape[-1])]
        zonly = int(np.sum(x.std(axis=-1) > 0)) == 1
        rows.append(dict(trace_name=md['trace_name'], augs='|'.join(augs), n_onsets=int(on.size),
                         snr_rn=snr_rn(x[0], on.min()) if on.size else np.nan,
                         z_only=zonly, eq='eq_overlay' in augs or 'eq_negative' in augs,
                         bandwidth=any(a.startswith('bandwidth') for a in augs), gap='gap' in augs,
                         noise_window='noise_window' in augs))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--config', default=CFG, help='augment config for the augmented windows')
    ap.add_argument('--augmented-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data = load_dataset(cache='full')
    cat = pd.read_csv(os.path.join(REPO, 'data', 'eq_bank', 'comcat_2001_2022.csv'))
    cat['t'] = pd.to_datetime(cat.time, utc=True).astype('int64') / 1e9
    co = pd.read_csv(os.path.join(REPO, 'data', 'qc', 'station_coords.csv'))
    coords = {(r.net, r.sta): (r.lat, r.lon) for r in co.itertuples()}
    bank = load_bank(os.path.join(REPO, 'data', 'eq_bank', 'eq_bank_v1'), cache='full')
    if a.augmented_only:
        tag = os.path.splitext(os.path.basename(a.config))[0].replace('su_picker_augment', 'augmented')
        augmented(data, bank, a.n, a.seed, a.config).to_csv(os.path.join(OUT, f'{tag}.csv'), index=False)
        return
    t = natural(data, cat, coords)
    t.to_csv(os.path.join(OUT, 'traces.csv'), index=False)
    print('natural done', flush=True)
    m = data.metadata
    rs = m[m.source_volcano == 'Mt_Rainier'].groupby(['station_network_code', 'station_code']).size()
    er = eq_rate(cat, coords, rs.index)
    er['n_traces'] = [int(rs.loc[(r.net, r.sta)]) for r in er.itertuples()]
    er.to_csv(os.path.join(OUT, 'eq_rate.csv'), index=False)
    print('eq rate done', flush=True)
    augmented(data, bank, a.n, a.seed, a.config).to_csv(os.path.join(OUT, 'augmented.csv'), index=False)
    print('augmented done', flush=True)


if __name__ == '__main__':
    main()
