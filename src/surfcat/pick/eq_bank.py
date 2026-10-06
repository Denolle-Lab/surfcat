"""SeisBench dataset of earthquake clips the su picker must NOT pick.

Built from the PNWstore clips fetched by scripts/fetch_eq_bank_pnwstore.py
(targets from scripts/su_eq_targets.py: same stations and bands as the su
train/dev data, 2001-2022, no Mt Hood, no su pick inside the clip).  Every
clip is on the su grid conventions (100 Hz, ZNE, raw counts, demeaned per
segment, zeros for gaps):

    sample 0 = predicted P - 90 s,   24,000 samples (240 s)

`trace_p_arrival_sample` / `trace_s_arrival_sample` are iasp91 predictions
from the ComCat origin, so they are only good to a second or two; they place
the earthquake in a window, they are never labels.

A clip goes in only if the earthquake is visible on Z: the 1-20 Hz 2 s RMS
envelope peak from P-5 s to S+20 s (P+60 s without S) is at least
MIN_BURST x the envelope median in the 80-10 s before P.  An invisible
earthquake is just noise, which the noise windows already cover.  Clips
with any Z gap are dropped too: overlaid, a gap is a step in the noise level
(and in DC, segments are demeaned apart), i.e. a fake broadband onset.  Clips with station glitches (glitch_scores) go
too: the bank should hold earthquakes, not instrument faults.

Usage:  python -m surfcat.pick.eq_bank [--workers 24]
"""
import argparse
import glob
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from surfcat.pick.training_set import COMPONENTS, REPO, SR, to_grid

BANK = os.path.join(REPO, 'data', 'eq_bank')
DATASET = os.path.join(BANK, 'eq_bank_v1')
PRE_S, N_SAMPLES = 90.0, 24000
P_SAMPLE = int(PRE_S * SR)
MIN_BURST = 3.0
MAX_SPIKY, MAX_ASYM = 7.0, 0.97   # glitch_scores(); thresholds set by eye on 2026-10-02
BROADBAND = ('BH', 'HH')
MAX_GAP = 0.0      # any zero-filled gap is a noise-level / DC step in the window
FNAME = re.compile(r'(?P<net>[^.]+)\.(?P<sta>[^.]+)\.(?P<band>[A-Z]{2})__(?P<evid>.+)\.mseed$')
_BP = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')


def burst_ratio(z, p, s=None):
    n = int(2 * SR)
    f = sosfiltfilt(_BP, z.astype(float))
    env = np.sqrt(np.convolve(f ** 2, np.ones(n) / n, 'same'))
    pre = env[max(p - int(80 * SR), 0):p - int(10 * SR)]
    end = (s + int(20 * SR)) if s is not None else p + int(60 * SR)
    post = env[p - int(5 * SR):min(end, len(env))]
    pre = pre[pre > 0]
    if pre.size < 100 or post.size == 0:
        return np.nan
    return float(post.max() / np.median(pre))


def glitch_scores(z):
    """Station-glitch measures on raw Z (telemetry spikes, DC steps, recovery curves).

    spiky: over 1 s blocks louder than 3x the median block RMS, the largest
    peak / RMS.  A one- or two-sample spike gives up to 10 (sqrt of 100
    samples); earthquake waves stay near 2-5.
    asym: over 0.5 s blocks louder than 10x the median, the largest
    |mean| / RMS: one-sided transients (DC steps, recovery curves) give ~1,
    oscillating waves give little.  Low-frequency regional waves on
    broadbands also reach ~1, so asym is only used on short-period bands.
    """
    z = z.astype(float) - np.median(z)

    def blocks(n):
        b = z[:len(z) // n * n].reshape(-1, n)
        return b, np.sqrt((b ** 2).mean(1)) + 1e-12

    b, rms = blocks(100)
    loud = rms > 3 * np.median(rms)
    spiky = float((np.abs(b).max(1) / rms)[loud].max()) if loud.any() else 0.0
    b, rms = blocks(50)
    loud = rms > 10 * np.median(rms)
    asym = float((np.abs(b.mean(1)) / rms)[loud].max()) if loud.any() else 0.0
    return spiky, asym


def _load(args):
    import obspy
    from obspy import UTCDateTime
    path, start, s_offset, band = args
    try:
        st = obspy.read(path)
    except Exception as e:                             # noqa: BLE001
        return None, f'read: {e}'
    locs = sorted({tr.stats.location or '--' for tr in st})
    if len(locs) > 1:
        st = st.select(location='' if locs[0] == '--' else locs[0])
    data, native, gap = to_grid(st, UTCDateTime(start), n=N_SAMPLES)
    comps = ''.join(COMPONENTS[i] for i in range(3) if np.any(data[i]))
    if 'Z' not in comps:
        return None, 'no vertical'
    if gap > MAX_GAP:
        return None, f'gappy (Z gap fraction {gap:.2f})'
    spiky, asym = glitch_scores(data[0])
    if spiky >= MAX_SPIKY or (band not in BROADBAND and asym >= MAX_ASYM):
        return None, f'glitch (spiky {spiky:.1f}, asym {asym:.2f})'
    s = P_SAMPLE + int(round(s_offset * SR)) if np.isfinite(s_offset) else None
    burst = burst_ratio(data[0], P_SAMPLE, s)
    if not np.isfinite(burst) or burst < MIN_BURST:
        return None, f'not visible (burst {burst:.2f})'
    return (data, dict(trace_sampling_rate_native_hz=native, trace_components=comps,
                       trace_n_components=len(comps), trace_gap_fraction=round(float(gap), 4),
                       trace_channel_codes=','.join(sorted({tr.stats.channel for tr in st})),
                       trace_burst=round(burst, 2),
                       trace_spiky=round(spiky, 2), trace_asym=round(asym, 2))), None


def load_bank(path=DATASET, **kw):
    import seisbench.data as sbd
    kw = {'sampling_rate': 100, 'component_order': COMPONENTS, **kw}
    return sbd.WaveformDataset(path, **kw)


def main():
    import seisbench.data as sbd

    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=DATASET)
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()

    t = pd.read_csv(os.path.join(BANK, 'targets.csv'))
    files = {tuple(FNAME.search(os.path.basename(p)).group('net', 'sta', 'band', 'evid')): p
             for p in glob.glob(os.path.join(BANK, 'mseed', '*.mseed'))}
    t['path'] = [files.get((r.net, r.sta, r.band, str(r.evid))) for r in t.itertuples()]
    t = t[t.path.notna()].reset_index(drop=True)
    s_off = (pd.to_datetime(t.s_time) - pd.to_datetime(t.p_time)).dt.total_seconds()
    print(f'{len(t)} fetched clips')

    os.makedirs(args.out, exist_ok=True)
    skipped = []
    jobs = [(r.path, r.starttime, so, r.band) for r, so in zip(t.itertuples(), s_off.fillna(np.nan))]
    with sbd.WaveformDataWriter(os.path.join(args.out, 'metadata.csv'),
                                os.path.join(args.out, 'waveforms.hdf5')) as w, \
            Pool(args.workers) as pool:
        w.data_format = {'dimension_order': 'CW', 'component_order': COMPONENTS,
                         'measurement': 'velocity', 'unit': 'counts',
                         'instrument_response': 'not restituted'}
        for r, so, (res, err) in zip(t.itertuples(), s_off,
                                     pool.imap(_load, jobs, chunksize=16)):
            if res is None:
                skipped.append(dict(path=r.path, reason=err))
                continue
            data, info = res
            w.add_trace({
                'trace_name_original': os.path.basename(r.path),
                'source_id': r.evid, 'source_type': f'earthquake_{r.kind}',
                'source_origin_time': r.origin_time, 'source_latitude_deg': r.lat,
                'source_longitude_deg': r.lon, 'source_depth_km': r.depth_km,
                'source_magnitude': r.mag, 'path_ep_distance_km': r.dist_km,
                'station_network_code': r.net, 'station_code': r.sta,
                'station_channel_code': r.band, 'trace_sampling_rate_hz': SR,
                'trace_start_time': r.starttime,
                'trace_p_arrival_sample': P_SAMPLE,
                'trace_s_arrival_sample': P_SAMPLE + int(round(so * SR)) if np.isfinite(so) else np.nan,
                'split': r.split, **info}, data)
    sk = pd.DataFrame(skipped, columns=['path', 'reason'])
    sk.to_csv(os.path.join(args.out, 'skipped.csv'), index=False)
    print(f'skipped {len(sk)}:', sk.reason.str.split(' ').str[0].value_counts().to_dict())


if __name__ == '__main__':
    main()
