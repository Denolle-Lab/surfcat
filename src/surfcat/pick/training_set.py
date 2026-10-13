"""SeisBench dataset of 600 s su clips for the first-arrival picker.

One trace per (event, station, instrument band), cut from the clips fetched in
phasenet-retrain (scripts/legacy_su/fetch_su_waveforms_*.py): 180 s before the
analyst pick and 420 s after.  Every clip is stored on the same grid,

    sample 0 = pick time - 180 s,   100 Hz,   60,000 samples,   ZNE,

so the first arrival sits at sample 18,000 in storage.  Training crops a
shorter window at a random offset (see augment.py), so the fixed storage
position is never what the model sees.

Conventions:
- Clips at other sample rates are resampled to 100 Hz per contiguous segment.
  The pick sample is set on the 100 Hz grid, never carried over from the
  native one (the sampling-rate bug from 2026-09-10).
- Gaps and missing components are zeros.  `trace_gap_fraction` and
  `trace_n_components` record them so augmentations and evaluation can tell
  real zeros from missing data.
- Horizontal codes 1/2 are stored as N/E.  Raw counts, demeaned per segment;
  no response removal.
- The first arrival is the earliest analyst pick of the event at the station,
  P or S.  Picks of other su events at the same station that fall inside the
  clip go in `trace_other_arrival_samples` so they can be labelled too.
- `split` uses SeisBench values (train, dev, test) from the frozen
  splits/su_picker_v1.csv; `role` keeps test_time and test_volcano apart.

su_picks.txt stores pick times to the whole second, so every label carries up
to 1 s of quantisation error.

Usage:  python -m surfcat.pick.training_set [--out data/su_picker_v1] [--workers 24]
"""
import argparse
import glob
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from surfcat.pick.split import read_su_picks

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
CLIPS = '/home/ak287/phasenet-retrain/data/su_waveforms'
SPLIT = os.path.join(REPO, 'splits', 'su_picker_v1.csv')
EXCLUDE_LATE = os.path.join(REPO, 'splits', 'su_picker_v1_exclude.csv')
EXCLUDE_FAR = os.path.join(REPO, 'splits', 'su_picker_v1_exclude_far.csv')  # 2026-10-09
EXCLUDE = (EXCLUDE_LATE, EXCLUDE_FAR)
DATASET = os.path.join(REPO, 'data', 'su_picker_v1')

SR = 100.0
PRE_S = 180.0
N_SAMPLES = 60000
PICK_SAMPLE = int(PRE_S * SR)
COMPONENTS = 'ZNE'
COMPONENT_MAP = {'Z': 0, 'N': 1, '1': 1, 'E': 2, '2': 2}
SPLIT_NAMES = {'train': 'train', 'val': 'dev',
               'test_time': 'test', 'test_volcano': 'test'}

FNAME = re.compile(r'(?P<net>[^.]+)\.(?P<sta>[^.]+)\.(?P<band>[A-Z]{2})__'
                   r'(?P<t>\d{4}-\d\d-\d\dT\d{6})\.mseed$')


def clip_index(clip_dir=CLIPS):
    """Every clip on disk, with its event, station, band and pick time."""
    rows = []
    for path in glob.glob(os.path.join(clip_dir, '*', '*.mseed')):
        m = FNAME.search(os.path.basename(path))
        rows.append(dict(orid=int(os.path.basename(os.path.dirname(path))),
                         net=m['net'], sta=m['sta'], band=m['band'],
                         pick_time=pd.to_datetime(m['t'], format='%Y-%m-%dT%H%M%S'),
                         path=path))
    return pd.DataFrame(rows)


def to_grid(stream, t0, sr=SR, n=N_SAMPLES):
    """Place a stream on the fixed ZNE grid starting at t0.

    Returns (data[3, n] float32, native sample rate, gap fraction on Z).
    """
    data = np.zeros((3, n), dtype=np.float32)
    covered = np.zeros((3, n), dtype=bool)
    native = stream[0].stats.sampling_rate if len(stream) else np.nan
    for tr in stream:
        comp = COMPONENT_MAP.get(tr.stats.channel[-1])
        if comp is None or tr.stats.npts < 2:
            continue
        tr = tr.copy()
        tr.data = tr.data.astype(np.float64)
        tr.data -= tr.data.mean()
        if tr.stats.sampling_rate != sr:
            tr.resample(sr, no_filter=True)   # FFT resampling already band-limits; the
                                              # extra Chebyshev pre-filter fails on upsampling
        i0 = int(round((tr.stats.starttime - t0) * sr))
        a, b = max(i0, 0), min(i0 + tr.stats.npts, n)
        if b <= a:
            continue
        data[comp, a:b] = tr.data[a - i0:b - i0]
        covered[comp, a:b] = True
    return data, native, 1.0 - covered[0].mean()


def _load(args):
    import obspy
    from obspy import UTCDateTime
    path, pick_time, location = args
    try:
        st = obspy.read(path)
    except Exception as e:                             # noqa: BLE001
        return None, f'read: {e}'
    locs = {tr.stats.location or '--' for tr in st}
    if len(locs) > 1:
        keep = location if location in locs else sorted(locs)[0]
        st = st.select(location='' if keep == '--' else keep)
    t0 = UTCDateTime(pick_time.to_pydatetime()) - PRE_S
    data, native, gap = to_grid(st, t0)
    comps = ''.join(COMPONENTS[i] for i in range(3) if np.any(data[i]))
    if 'Z' not in comps:
        return None, 'no vertical'
    return (data, dict(trace_sampling_rate_native_hz=native,
                       trace_components=comps, trace_n_components=len(comps),
                       trace_gap_fraction=round(float(gap), 4),
                       trace_channel_codes=','.join(sorted({tr.stats.channel for tr in st})),
                       trace_start_time=str(t0))), None


def load_dataset(path=DATASET, exclude=EXCLUDE, **kw):
    """The stored dataset minus the traces in `exclude` (QC drops, e.g. late picks).

    `exclude` is one csv path or several (each with trace_name_original).  The
    default also drops events whose first pick is > 50 km from every volcano
    and the ComCat explosion uw61898676 (EXCLUDE_FAR, added 2026-10-09);
    pass exclude=EXCLUDE_LATE for the dataset the earlier runs trained on.

    The split stays frozen; QC works on traces.  SeisBench's filter() keeps the
    old index labels while get_sample() reads by position, so the index is
    reset here: afterwards metadata.index is the get_sample() position.
    """
    import seisbench.data as sbd
    kw = {'sampling_rate': 100, 'component_order': COMPONENTS, **kw}
    d = sbd.WaveformDataset(path, **kw)
    if exclude:
        paths = [exclude] if isinstance(exclude, str) else exclude
        drop = set().union(*(pd.read_csv(p).trace_name_original for p in paths))
        names = d.metadata.trace_name_original
        assert names.is_unique and drop <= set(names), 'exclude list does not match dataset'
        d.filter(~names.isin(drop).to_numpy(), inplace=True)
        d._metadata = d._metadata.reset_index(drop=True)
        d._rebuild_metadata_cache()
        d._build_trace_name_to_idx_dict()
    assert (d.metadata.index == np.arange(len(d))).all()
    return d


def build_metadata(clips, sp, split):
    """One row per (event, station, band): the clip of the earliest pick."""
    sp = sp.assign(location=sp.location.replace('', '--').fillna('--'))
    first = (sp.sort_values('pick_time')
               .drop_duplicates(['orid', 'net', 'sta'])
               [['orid', 'net', 'sta', 'pick_time', 'iphase', 'quality', 'location']])
    m = clips.merge(first, on=['orid', 'net', 'sta', 'pick_time'], how='inner')
    m = m.merge(split[['orid', 'evid', 'volcano', 'era', 'role']], on='orid', how='inner')

    # Other su events picked at the same station inside the same clip.
    by_sta = {k: g.set_index('orid').pick_time
              for k, g in first.groupby(['net', 'sta'])}
    others = []
    for r in m.itertuples():
        t = by_sta[(r.net, r.sta)]
        t = t[(t.index != r.orid)
              & (t > r.pick_time - pd.Timedelta(seconds=PRE_S))
              & (t < r.pick_time + pd.Timedelta(seconds=N_SAMPLES / SR - PRE_S))]
        s = sorted(PICK_SAMPLE + int(round((x - r.pick_time).total_seconds() * SR))
                   for x in t)
        others.append(';'.join(map(str, s)))
    m['trace_other_arrival_samples'] = others
    return m.sort_values(['orid', 'net', 'sta', 'band']).reset_index(drop=True)


def main():
    import seisbench.data as sbd

    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'data', 'su_picker_v1'))
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=None, help='first N clips, for a pilot')
    args = ap.parse_args()

    meta = build_metadata(clip_index(), read_su_picks(), pd.read_csv(SPLIT))
    if args.limit:
        meta = meta.head(args.limit)
    print(f'{len(meta)} clips from {meta.orid.nunique()} events')

    os.makedirs(args.out, exist_ok=True)
    skipped = []
    jobs = [(r.path, r.pick_time, r.location) for r in meta.itertuples()]
    with sbd.WaveformDataWriter(os.path.join(args.out, 'metadata.csv'),
                                os.path.join(args.out, 'waveforms.hdf5')) as w, \
            Pool(args.workers) as pool:
        w.data_format = {'dimension_order': 'CW', 'component_order': COMPONENTS,
                         'measurement': 'velocity', 'unit': 'counts',
                         'instrument_response': 'not restituted'}
        for r, (res, err) in zip(meta.itertuples(),
                                 pool.imap(_load, jobs, chunksize=16)):
            if res is None:
                skipped.append(dict(path=r.path, reason=err))
                continue
            data, info = res
            w.add_trace({
                'trace_name_original': os.path.basename(r.path),
                'source_id': r.orid, 'source_evid': r.evid,
                'station_network_code': r.net, 'station_code': r.sta,
                'station_location_code': r.location, 'station_channel_code': r.band,
                'trace_sampling_rate_hz': SR,
                'trace_first_arrival_sample': PICK_SAMPLE,
                'trace_first_arrival_phase': r.iphase,
                'trace_first_arrival_time': str(r.pick_time),
                'trace_pick_quality': r.quality,
                'trace_other_arrival_samples': r.trace_other_arrival_samples,
                'source_volcano': r.volcano, 'source_era': r.era,
                'role': r.role, 'split': SPLIT_NAMES[r.role],
                **info}, data)
    pd.DataFrame(skipped, columns=['path', 'reason']).to_csv(
        os.path.join(args.out, 'skipped.csv'), index=False)
    print(f'skipped {len(skipped)}')


if __name__ == '__main__':
    main()
