"""Retrieval target list for every post-2002 su_picks station-pick.

Scope decision (2026-09-21): maximise the usable pick corpus, and consider
only events from 2002 onward, where PNSN continuous archiving exists.

The curated set is refetched rather than reused.  Its clips are 18,001
samples at 100 Hz -- 180 s with the onset pinned at sample 7000 (70 s) for
every trace -- so they cannot supply a window longer than 180 s or an onset
anywhere but 70 s.  `--missing-only` keeps the old, narrower behaviour.

su_picks already carries everything an FDSN request needs — net, sta,
location, seedchan and the pick time — so the manifest is built one row per
station-pick, with the window placed around the pick rather than around an
origin time (su_picks has no origin time).

Usage:  python scripts/build_su_retrieval_manifest.py [--pre-s SEC --post-s SEC]
Writes: data/su_retrieval_targets.csv
"""
import argparse
import os
import pandas as pd

SE = '/home/ak287/surface_events'
PC = '/home/ak287/PNW_Seismic_Event_Classification'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'su_retrieval_targets.csv')
CUTOFF = pd.Timestamp('2002-01-01')

ap = argparse.ArgumentParser()
ap.add_argument('--pre-s', type=float, default=180.0,
                help='seconds before the pick (default 180)')
ap.add_argument('--post-s', type=float, default=420.0,
                help='seconds after the pick (default 420, giving a 600 s clip)')
ap.add_argument('--missing-only', action='store_true',
                help='only events absent from the curated set. Off by default: the '
                     'curated clips are 180 s with the onset pinned at 70 s, so they '
                     'cannot supply a longer window and every post-2002 event is '
                     'refetched.')
args = ap.parse_args()

sp = pd.read_csv(f'{SE}/data/events/su_picks.txt', sep='|', skipinitialspace=True)
sp.columns = [c.strip() for c in sp.columns]
for c in sp.columns:
    if sp[c].dtype == object:
        sp[c] = sp[c].str.strip()
sp['orid'] = pd.to_numeric(sp.orid)
sp['evid'] = pd.to_numeric(sp.evid)
sp['pick_time'] = pd.to_datetime(sp.date, format='%Y/%m/%d %H:%M:%S', errors='coerce')

ex = pd.read_csv(f'{PC}/results/exotic_metadata.csv', low_memory=False)
have = set(pd.to_numeric(
    ex.loc[ex.source_type == 'surface event', 'event_id'].str.extract(r'(\d+)')[0]))

ev_time = sp.groupby('orid').pick_time.min()
keep = ev_time[ev_time >= CUTOFF].index
if args.missing_only:
    keep = keep.difference(pd.Index(sorted(have)))
tgt = sp[sp.orid.isin(keep) & sp.pick_time.notna()].copy()

tgt['location'] = tgt.location.replace('', '--').fillna('--')
tgt['starttime'] = tgt.pick_time - pd.Timedelta(seconds=args.pre_s)
tgt['endtime'] = tgt.pick_time + pd.Timedelta(seconds=args.post_s)
# request all three components, not just the picked one
tgt['channel'] = tgt.seedchan.str[:2] + '?'

tgt = (tgt[['orid', 'evid', 'net', 'sta', 'location', 'seedchan', 'channel',
            'iphase', 'quality', 'pick_time', 'starttime', 'endtime']]
       .sort_values(['pick_time', 'net', 'sta']).reset_index(drop=True))
tgt.to_csv(OUT, index=False)

print(f'retrieval targets : {len(tgt):,} station-picks across {tgt.orid.nunique():,} events')
print(f'window            : -{args.pre_s:g} s / +{args.post_s:g} s around the pick '
      f'({args.pre_s + args.post_s:g} s clip)')
print(f'volume            : {len(tgt) * 3 * (args.pre_s + args.post_s) / 3600:.0f} channel-hours '
      f'at 3 components')
print(f'written to        : {os.path.relpath(OUT, REPO)}')
print('\nby network:')
print(tgt.net.value_counts().to_string())
print('\nby year:')
print(tgt.groupby(tgt.pick_time.dt.year).agg(picks=('orid', 'size'),
                                             events=('orid', 'nunique')).to_string())
print('\nphase:')
print(tgt.iphase.value_counts().to_string())
print('\nstations per event:')
print(tgt.groupby('orid').sta.nunique().value_counts().sort_index().head(8).to_string())
