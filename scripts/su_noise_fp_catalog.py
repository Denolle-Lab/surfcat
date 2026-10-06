"""Do the dev noise windows that the v1 pickers trigger on contain real events?

Runs the best-F1 checkpoints of v1_gaussian and v1_triangle on the dev split
(same fixed windows as training), keeps the noise windows, and checks each
against
  - ComCat (USGS FDSN): earthquakes whose predicted P (hypocentral distance /
    6 km/s) at the station falls inside the window,
  - su_picks.txt: any su pick at the same station inside the window.
Windows without a pick are the base rate for "window contains an event".

Output: data/qc/noise_fp/noise_windows.csv
Usage:  python scripts/su_noise_fp_catalog.py
"""
import os

import numpy as np
import pandas as pd
import torch
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth
from torch.utils.data import DataLoader

from surfcat.pick import augment as A
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.split import VOLCANO_STATIONS, read_su_picks
from surfcat.pick.train import RUNS, Windows
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'noise_fp')
THRESHOLD, VP, PAD_S = 0.3, 6.0, 2.0


def window_starts(data, idx, pipeline):
    """Window start sample and noise flag per trace (the dev draw is deterministic)."""
    rows = []
    for i in idx:
        state = {'X': data.get_sample(int(i))}
        for step in pipeline[:2]:  # CollectArrivals, OnsetWindow
            step(state)
        m = state['X'][1]
        rows.append((m['_window_start'], 'noise_window' in m.get(A.AUGS, ())))
    return np.array(rows)


def predict(model, data, idx, pipeline, device):
    loader = DataLoader(Windows(data, idx, pipeline), batch_size=64, num_workers=16)
    probs = []
    with torch.no_grad():
        for x, _, _ in loader:
            probs.append(model(x.to(device), logits=False)[:, 0].cpu().numpy())
    p = np.concatenate(probs)
    return p.max(1), p.argmax(1)


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_dataset(cache='full')
    data.preload_waveforms()
    meta = data.metadata
    idx = meta.index[meta.split == 'dev'].to_numpy()
    cfg = A.load_config(os.path.join(RUNS, 'v1_gaussian', 'su_picker_augment.yaml'))
    pipeline = A.build_pipeline(data, 'dev', cfg)
    ws = window_starts(data, idx, pipeline)

    df = meta.loc[idx, ['trace_name', 'station_network_code', 'station_code',
                        'station_channel_code', 'trace_start_time', 'source_volcano']].copy()
    df['window_start'], df['noise'] = ws[:, 0].astype(int), ws[:, 1].astype(bool)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for run in ('gaussian', 'triangle'):
        model = SuSpecPicker.load(os.path.join(RUNS, f'v1_{run}', 'best_f1')).to(device).eval()
        peak, at = predict(model, data, idx, pipeline, device)
        df[f'{run}_peak'], df[f'{run}_at'] = peak, at
    df = df[df.noise].copy()
    t0 = df.trace_start_time.map(UTCDateTime) + df.window_start / 100
    df['win_t0'] = t0.astype(str)
    print(f'{len(df)} dev noise windows')

    sta = pd.read_csv(VOLCANO_STATIONS).drop_duplicates(['Network', 'Station'])
    sta = {(n, s): (la, lo) for n, s, la, lo in
           sta[['Network', 'Station', 'Latitude', 'Longitude']].itertuples(index=False)}
    iris = Client('IRIS')
    for n, s in set(zip(df.station_network_code, df.station_code)) - set(sta):
        st = iris.get_stations(network=n, station=s, level='station')[0][0]
        sta[(n, s)] = (st.latitude, st.longitude)
    su = read_su_picks()
    su['t'] = su.pick_time.map(lambda t: UTCDateTime(t.to_pydatetime()))
    client = Client('USGS')

    eq_rows, su_rows = [], []
    for (i, r), w0 in zip(df.iterrows(), t0):
        w1 = w0 + 120
        lat, lon = sta[(r.station_network_code, r.station_code)]
        try:
            cat = client.get_events(starttime=w0 - 90, endtime=w1, latitude=lat,
                                    longitude=lon, maxradius=4.0, minmagnitude=-1)
        except Exception:  # FDSNNoDataException: nothing in range
            cat = []
        hits = []
        for ev in cat:
            o = ev.preferred_origin() or ev.origins[0]
            dist = gps2dist_azimuth(lat, lon, o.latitude, o.longitude)[0] / 1e3
            depth = (o.depth or 0) / 1e3
            tp = o.time + np.hypot(dist, depth) / VP
            if w0 - PAD_S <= tp <= w1 + PAD_S:
                mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
                hits.append(dict(sample=(tp - w0) * 100, dist_km=dist,
                                 mag=mag.mag if mag else np.nan,
                                 etype=ev.event_type or ''))
        eq_rows.append(hits)
        s = su[(su.net == r.station_network_code) & (su.sta == r.station_code)
               & (su.t >= w0) & (su.t <= w1)]
        su_rows.append([(t - w0) * 100 for t in s.t])

    df['eq_n'] = [len(h) for h in eq_rows]
    df['eq_samples'] = [';'.join(f"{h['sample']:.0f}" for h in hs) for hs in eq_rows]
    df['eq_dist_km'] = [';'.join(f"{h['dist_km']:.0f}" for h in hs) for hs in eq_rows]
    df['eq_mag'] = [';'.join(f"{h['mag']:.1f}" for h in hs) for hs in eq_rows]
    df['eq_type'] = [';'.join(h['etype'] for h in hs) for hs in eq_rows]
    df['su_n'] = [len(s) for s in su_rows]
    df['su_samples'] = [';'.join(f'{s:.0f}' for s in ss) for ss in su_rows]
    for run in ('gaussian', 'triangle'):
        picked = df[f'{run}_peak'] >= THRESHOLD
        near = [any(abs(float(s) - a) <= 300 for s in (e + ';' + u).strip(';').split(';') if s)
                for a, e, u in zip(df[f'{run}_at'], df.eq_samples, df.su_samples)]
        df[f'{run}_fp'], df[f'{run}_fp_explained'] = picked, picked & np.array(near)
    df.to_csv(os.path.join(OUT, 'noise_windows.csv'), index=False)

    has_eq, has_su = df.eq_n > 0, df.su_n > 0
    for run in ('gaussian', 'triangle'):
        fp = df[f'{run}_fp']
        print(f'{run}: {fp.sum()} FP / {len(df)} noise windows; '
              f'eq in window {has_eq[fp].mean():.0%} (FP) vs {has_eq[~fp].mean():.0%} (no pick); '
              f'su in window {has_su[fp].mean():.0%} vs {has_su[~fp].mean():.0%}; '
              f'pick within 3 s of a catalog arrival: {df[f"{run}_fp_explained"].sum()}')


if __name__ == '__main__':
    main()
