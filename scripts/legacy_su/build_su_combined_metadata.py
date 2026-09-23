"""Overlap audit of the SU source datasets + one combined event-level table.

Join key is `orid`, the PNSN origin id.  Verified here: exotic_metadata's
`pnsn<N>`, Event_Data_Final's `event_ID`, the ELEP `evt_id` columns and
common_dataset's `pnsn<N>` all live in the orid space.  su_picks' `evid`
is a *different* id space (ComCat-style, 10117193..61979221) and matches
nothing else, so joining on evid returns zero rows.

The observer catalogues (Wes_Cat_*) carry no event id at all; they are
joined on time with a stated tolerance, and the match rate is reported
rather than assumed.

Usage:  python scripts/build_su_combined_metadata.py
Writes: data/su_combined_metadata.csv
"""
import os
import pandas as pd

SE = '/home/ak287/surface_events'
PC = '/home/ak287/PNW_Seismic_Event_Classification'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'su_combined_metadata.csv')
TOL = pd.Timedelta('5min')          # observer-catalogue time join


def orid_of(s):
    return pd.to_numeric(s.astype(str).str.extract(r'(\d+)')[0], errors='coerce')


def rule(n):
    print('\n' + '=' * 78 + f'\n{n}\n' + '=' * 78)


# ----------------------------------------------------------------- sources
sp = pd.read_csv(f'{SE}/data/events/su_picks.txt', sep='|', skipinitialspace=True)
sp.columns = [c.strip() for c in sp.columns]
for c in sp.columns:
    if sp[c].dtype == object:
        sp[c] = sp[c].str.strip()
sp['orid'] = pd.to_numeric(sp.orid)
sp['evid'] = pd.to_numeric(sp.evid)
sp['dt'] = pd.to_datetime(sp.date, format='%Y/%m/%d %H:%M:%S', errors='coerce')

ex = pd.read_csv(f'{PC}/results/exotic_metadata.csv', low_memory=False)
ex['orid'] = orid_of(ex.event_id)
ex_su = ex[ex.source_type == 'surface event']

cd = pd.read_csv(f'{PC}/results/common_dataset.csv', low_memory=False,
                 usecols=['event_id', 'source_type'])
cd['orid'] = orid_of(cd.event_id)
cd_su = cd[cd.source_type == 'surface event']

edf = pd.read_csv(f'{SE}/events/Event_Data_Final.csv').rename(columns={'event_ID': 'orid'})
edw = pd.read_csv(f'{SE}/events/Event_Data_w_labels.csv').rename(columns={'event_ID': 'orid'})
bb = pd.read_csv(f'{SE}/data/bb_elep_picks_su.csv').rename(columns={'evt_id': 'orid'})
mbf = pd.read_csv(f'{SE}/data/mbf_elep_picks_su.csv').rename(columns={'evt_id': 'orid'})

sets = {
    'su_picks':         set(sp.orid),
    'exotic_meta_su':   set(ex_su.orid.dropna()),
    'exotic_meta_other': set(ex.loc[ex.source_type != 'surface event', 'orid'].dropna()),
    'common_dataset':   set(cd_su.orid.dropna()),
    'Event_Data_Final': set(edf.orid),
    'Event_Data_w_lab': set(edw.orid),
    'elep_bb':          set(bb.orid),
    'elep_mbf':         set(mbf.orid),
}

rule('1. EACH SOURCE AGAINST su_picks (join key = orid)')
base = sets['su_picks']
print(pd.DataFrame([
    dict(dataset=k, events=len(s), in_su_picks=len(s & base),
         pct=round(100 * len(s & base) / len(s), 2), outside=len(s - base))
    for k, s in sets.items()]).to_string(index=False))

rule('2. PAIRWISE OVERLAP (shared events; diagonal = set size)')
M = pd.DataFrame({a: {b: len(sets[a] & sets[b]) for b in sets} for a in sets})
print(M.to_string())

rule('3. UNION')
union = set().union(*sets.values())
naive = sum(len(s) for s in sets.values())
print(f'union of all id-bearing sources : {len(union):,}')
print(f'su_picks alone                  : {len(base):,}')
print(f'outside su_picks                : {len(union - base):,}')
print(f'naive sum of sizes              : {naive:,} ({naive / len(union):.2f}x inflation)')

# ----------------------------------------------- Wes's ground-truth table
rule("4. WES'S OBSERVER CATALOGUES (reviewed ground truth, no event id)")
WES = os.path.join(REPO, 'data', 'wes_ground_truth.csv')
if not os.path.exists(WES):
    raise SystemExit('run scripts/build_wes_ground_truth.py first')
wes = pd.read_csv(WES)
print(f'{len(wes)} reviewed rows across {wes.volcano.nunique()} volcanoes; '
      f'{wes.orid.notna().sum()} matched to an orid, {wes.orid.isna().sum()} with no '
      'catalogue counterpart')
print(wes.groupby('volcano').agg(rows=('remark', 'size'),
                                 matched=('orid', 'count')).to_string())
print('\nevidence tier (A imagery / B analysis / C probable / D unknown / E descriptive):')
print(wes.evidence_tier.value_counts().to_string())

wes_m = (wes.dropna(subset=['orid']).sort_values('start').groupby('orid')
         .agg(wes_volcano=('volcano', 'first'),
              wes_start=('start', 'first'),
              wes_end=('end', 'first'),
              wes_duration_s=('duration_s', 'first'),
              wes_evidence_tier=('evidence_tier', 'first'),
              wes_process=('process', 'first'),
              wes_instruments=('instruments_detected', 'first'),
              wes_remark=('remark', lambda s: ' | '.join(x for x in s.dropna())),
              wes_match_offset_s=('match_offset_s', 'first')).reset_index())
sets['wes_ground_truth'] = set(wes_m.orid)

# --------------------------------------------------------- combined table
rule('5. COMBINED TABLE')
union = set().union(*sets.values())
t = pd.DataFrame({'orid': sorted(union)})

g = sp.groupby('orid')
t = t.merge(pd.DataFrame({
    'evid': g.evid.first(),
    'time_first_pick': g.dt.min(),
    'n_picks': g.size(),
    'n_stations': g.sta.nunique(),
    'n_P': g.iphase.apply(lambda s: (s == 'P').sum()),
    'n_S': g.iphase.apply(lambda s: (s == 'S').sum()),
    'mean_pick_quality': g.quality.mean().round(3),
    'networks': g.net.apply(lambda s: '|'.join(sorted(set(s)))),
}).reset_index(), on='orid', how='left')

ge = ex.groupby('orid')
t = t.merge(pd.DataFrame({
    'exotic_source_type': ge.source_type.first(),
    'n_traces': ge.size(),
    'trace_start_first': ge.trace_start_time.min(),
    'sampling_rate_hz': ge.trace_sampling_rate_hz.first(),
}).reset_index(), on='orid', how='left')

t = t.merge(cd_su.groupby('orid').size().rename('n_common_dataset_rows').reset_index(),
            on='orid', how='left')

cols = ['orid', 'location_latitude', 'location_longitude', 'location_uncertainty(m)',
        'origin_time', 'direction(degrees)', 'duration(sec)', 'velocity(m/s)',
        'number_of_stations', 'Label']
t = t.merge(edf[cols].drop_duplicates('orid').rename(columns={'Label': 'edf_remark'}),
            on='orid', how='left')

t = t.merge(mbf.groupby('orid').agg(elep_volcano=('associated_volcano', 'first'),
                                    elep_mbf_mean_snr=('snr', 'mean')).round(3).reset_index(),
            on='orid', how='left')
t = t.merge(bb.groupby('orid').pick_error.mean().round(3)
            .rename('elep_bb_mean_pick_error').reset_index(), on='orid', how='left')

t = t.merge(wes_m, on='orid', how='left')

for k, s in sets.items():
    t[f'in_{k}'] = t.orid.isin(s)

t['time'] = t.time_first_pick.fillna(
    pd.to_datetime(t.origin_time, errors='coerce', utc=True).dt.tz_localize(None))
t['year'] = t.time.dt.year
t['n_sources'] = t[[c for c in t.columns if c.startswith('in_')]].sum(axis=1)
t = t.sort_values('time').reset_index(drop=True)

t.to_csv(OUT, index=False)
print(f'rows (unique orid) {len(t):,}   columns {t.shape[1]}   -> {os.path.relpath(OUT, REPO)}')
print('\nevents by number of sources they appear in:')
print(t.n_sources.value_counts().sort_index().to_string())
print('\nnon-null coverage (%), merged fields:')
print((t.notna().sum() / len(t) * 100).round(1)
      .drop([c for c in t.columns if c.startswith('in_')]).to_string())
print('\nevents per era:')
print(t.groupby(pd.cut(t.year, [1969, 2001, 2005, 2010, 2015, 2021, 2030])).size().to_string())
