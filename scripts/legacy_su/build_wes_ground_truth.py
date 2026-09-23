"""Wes's observer catalogues as a first-class ground-truth table.

`Wes_Cat_{rainier,st_helens,hood}.csv` are a seismologist's own reviewed
log, not an analyst filing queue: each row has a start and an end time, a
per-instrument detection record and a free-text remark that usually states
how the event was confirmed.  That makes it the only source in the corpus
carrying physical verification, so it is parsed on its own terms here and
only then matched to the seismic catalogue.

The three files do not share a schema (Rainier names its columns, the other
two leave the end time as `Unnamed: 2`) and each carries different station
columns, so they are normalised before being concatenated.

Usage:  python scripts/build_wes_ground_truth.py
Writes: data/wes_ground_truth.csv
"""
import os
import re
import pandas as pd

SE = '/home/ak287/surface_events'
PC = '/home/ak287/PNW_Seismic_Event_Classification'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'wes_ground_truth.csv')
TOL = pd.Timedelta('5min')

# volcano, file, start col, end col, instrument columns to keep as detections
SPEC = [
    ('Mt_Rainier',   'Wes_Cat_rainier',   'Time Start', 'Time End',   ['PR03', 'PR04', 'South Side']),
    ('Mt_St_Helens', 'Wes_Cat_st_helens', 'Time',       'Unnamed: 2', ['GUAC']),
    ('Mt_Hood',      'Wes_Cat_hood',      'Time',       'Unnamed: 2', ['Infra']),
]


def evidence_tier(remark):
    """A independent imagery · B confirmed by analysis · C probable/queried
    · D explicitly unknown · E descriptive only."""
    if not isinstance(remark, str) or not remark.strip():
        return 'none'
    r = remark.lower()
    if re.search(r'video|photo|youtube|satellite|imagery|webcam|witness', r):
        return 'A'
    if re.search(r'confirm|verified|locate[dr]?\b|\.py\b|gauge|located', r):
        return 'B'
    if re.search(r'probable|possible|likely|maybe|\?', r):
        return 'C'
    if re.search(r'no idea|unknown|not sure|uncertain', r):
        return 'D'
    return 'E'


def process_class(remark):
    if not isinstance(remark, str):
        return None
    r = remark.lower()
    for pat, lab in [(r'debris flow|lahar', 'debris_flow'),
                     (r'outburst|flood', 'outburst_flood'),
                     (r'icefall|ice fall|serac', 'icefall'),
                     (r'rock ?fall', 'rockfall'),
                     (r'avalanche', 'avalanche'),
                     (r'glacier|glacial', 'glacier_other'),
                     (r'helicopter|plane|aircraft', 'anthropogenic')]:
        if re.search(pat, r):
            return lab
    return None


# ------------------------------------------------------------------ parse
rows = []
for volcano, fname, scol, ecol, stacols in SPEC:
    w = pd.read_csv(f'{SE}/events/{fname}.csv')
    d = pd.DataFrame({
        'volcano': volcano,
        'source_file': fname + '.csv',
        'date': w['Date'],
        'start': pd.to_datetime(w['Date'].astype(str) + ' ' + w[scol].astype(str),
                                format='mixed', errors='coerce'),
        'end': pd.to_datetime(w['Date'].astype(str) + ' ' + w[ecol].astype(str),
                              format='mixed', errors='coerce'),
        'seismic_flag': w['Seismic'].notna(),
        'remark': w['Remarks'],
    })
    # end before start = the event crossed midnight
    roll = d.end.notna() & d.start.notna() & (d.end < d.start)
    d.loc[roll, 'end'] += pd.Timedelta('1D')
    d['duration_s'] = (d.end - d.start).dt.total_seconds()
    d['instruments_detected'] = w[stacols].notna().apply(
        lambda r: '|'.join(c for c, v in zip(stacols, r) if v), axis=1).replace('', None)
    d['n_instruments'] = w[stacols].notna().sum(axis=1)
    rows.append(d)

wes = pd.concat(rows, ignore_index=True)
wes['evidence_tier'] = wes.remark.apply(evidence_tier)
wes['process'] = wes.remark.apply(process_class)
wes['year'] = wes.start.dt.year.fillna(
    pd.to_datetime(wes.date, errors='coerce').dt.year)

# ------------------------------------- match to the seismic catalogue pool
sp = pd.read_csv(f'{SE}/data/events/su_picks.txt', sep='|', skipinitialspace=True)
sp.columns = [c.strip() for c in sp.columns]
sp['orid'] = pd.to_numeric(sp.orid)
sp['dt'] = pd.to_datetime(sp.date.str.strip(), format='%Y/%m/%d %H:%M:%S', errors='coerce')
pool = [sp.groupby('orid').dt.min().reset_index().rename(columns={'dt': 't'})]

edf = pd.read_csv(f'{SE}/events/Event_Data_Final.csv').rename(columns={'event_ID': 'orid'})
pool.append(pd.DataFrame({'orid': edf.orid,
                          't': pd.to_datetime(edf.origin_time, utc=True,
                                              errors='coerce').dt.tz_localize(None)}))
ex = pd.read_csv(f'{PC}/results/exotic_metadata.csv', low_memory=False)
ex['orid'] = pd.to_numeric(ex.event_id.str.extract(r'(\d+)')[0])
ex['t'] = pd.to_datetime(ex.trace_start_time, utc=True, errors='coerce').dt.tz_localize(None)
pool.append(ex.groupby('orid').t.min().reset_index())

P = (pd.concat(pool).dropna(subset=['t']).drop_duplicates('orid')
     .sort_values('t').reset_index(drop=True))

ok = wes.dropna(subset=['start']).sort_values('start')
m = pd.merge_asof(ok, P, left_on='start', right_on='t', direction='nearest', tolerance=TOL)
m['match_offset_s'] = (m.start - m.t).dt.total_seconds().abs().round(1)
wes = wes.merge(m[['start', 'volcano', 'orid', 'match_offset_s']],
                on=['start', 'volcano'], how='left')
wes['in_seismic_catalogue'] = wes.orid.notna()

wes = wes.sort_values('start').reset_index(drop=True)
wes.to_csv(OUT, index=False)

# ----------------------------------------------------------------- report
def rule(n):
    print('\n' + '=' * 74 + f'\n{n}\n' + '=' * 74)


rule('WES GROUND-TRUTH TABLE')
print(f'{len(wes)} rows -> {os.path.relpath(OUT, REPO)}')
print(wes.groupby('volcano').agg(rows=('remark', 'size'),
                                 seismic=('seismic_flag', 'sum'),
                                 with_end=('duration_s', 'count'),
                                 matched=('orid', 'count')).to_string())

rule('EVIDENCE TIER')
print(wes.evidence_tier.value_counts().to_string())
print('\ntier x volcano:')
print(pd.crosstab(wes.evidence_tier, wes.volcano).to_string())

rule('PROCESS CLASS FROM REMARKS')
print(wes.process.value_counts(dropna=False).to_string())

rule('DURATION (from start/end, seconds)')
print(wes.duration_s.describe().round(1).to_string())

rule('COVERAGE AGAINST THE SEISMIC CATALOGUE')
print(f'matched to an orid within {TOL}: {wes.orid.notna().sum()} of {len(wes)}')
print(f'Wes rows with NO catalogue counterpart: {wes.orid.isna().sum()}')
print('\nby year:')
print(wes.groupby('year').agg(rows=('remark', 'size'), matched=('orid', 'count')).to_string())
print('\nunmatched, by evidence tier (verified events missing from the corpus):')
print(wes[wes.orid.isna()].evidence_tier.value_counts().to_string())
