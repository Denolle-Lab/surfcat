"""Event-level train / validation / test split for the su picker.

Rules (approved by Marine on 2026-09-24, see
docs/2026-09-23_su_picker_data_prep_plan.md, Splits):

- su events from 2001 on only.  Event time is the earliest analyst pick,
  because su_picks.txt has no origin time.
- Test, time holdout: every event from 2023 on.
- Test, volcano holdout: every Mt Hood event before 2023.
- Validation: 10% of the rest, drawn per volcano x era stratum.
- Train: everything else.
- Events are assigned whole, never split across roles.

An event's volcano is the most common nearest volcano (within 50 km) over the
stations that picked it.  Ties go to the volcano of the earliest pick.
Stations more than 50 km from every volcano count as Other and only decide
the volcano when no picking station is near one.

The frozen split lives in splits/ and is checked by
tests/unit/test_split_frozen.py.  Do not regenerate it once a model has been
trained against it; a new split gets a new version number.

Usage:  python -m surfcat.pick.split [--out splits/su_picker_v1.csv]
"""
import argparse
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd

SU_PICKS = '/home/ak287/surface_events/data/events/su_picks.txt'
VOLCANO_STATIONS = '/home/ak287/surface_events/data/station/Volcano_Metadata_50km.csv'

FIRST_YEAR = 2001
TEST_FROM = pd.Timestamp('2023-01-01')
HOLDOUT_VOLCANO = 'Mt_Hood'
VAL_FRACTION = 0.10
SEED = 20260924
ERA_EDGES = [2000, 2008, 2016, 2022, 2100]
ERA_LABELS = ['2001-08', '2009-16', '2017-22', '2023-']
OTHER = 'Other'


def read_su_picks(path=SU_PICKS):
    """su_picks.txt with stripped columns and a parsed pick time."""
    sp = pd.read_csv(path, sep='|', skipinitialspace=True)
    sp.columns = [c.strip() for c in sp.columns]
    for c in sp.columns:
        if sp[c].dtype == object:
            sp[c] = sp[c].str.strip()
    sp['pick_time'] = pd.to_datetime(sp.date, format='%Y/%m/%d %H:%M:%S')
    return sp


def nearest_volcano(path=VOLCANO_STATIONS):
    """One row per (net, sta): the closest volcano within 50 km."""
    v = pd.read_csv(path, index_col=0)
    v = v.sort_values(['Distance_from_volc', 'Volcano_Name'])
    v = v.drop_duplicates(['Network', 'Station'])
    return v.rename(columns={'Network': 'net', 'Station': 'sta',
                             'Volcano_Name': 'volcano'})[['net', 'sta', 'volcano']]


def event_table(sp, stations):
    """One row per su event from FIRST_YEAR on, with time, volcano and era."""
    sp = sp.merge(stations, on=['net', 'sta'], how='left')
    sp['volcano'] = sp.volcano.fillna(OTHER)
    sp = sp.sort_values(['orid', 'pick_time', 'net', 'sta'])

    def pick_volcano(v):
        near = v[v != OTHER]
        if near.empty:
            return OTHER
        counts = near.value_counts()
        tied = set(counts[counts == counts.iloc[0]].index)
        return next(x for x in near if x in tied)      # earliest pick wins a tie

    ev = sp.groupby('orid').agg(evid=('evid', 'first'),
                                time=('pick_time', 'min'),
                                n_picks=('pick_time', 'size'),
                                n_stations=('sta', 'nunique'),
                                volcano=('volcano', pick_volcano))
    ev = ev[ev.time.dt.year >= FIRST_YEAR].copy()
    ev['era'] = pd.cut(ev.time.dt.year, ERA_EDGES, labels=ERA_LABELS).astype(str)
    return ev.reset_index()


def assign_roles(ev, seed=SEED):
    ev = ev.sort_values('orid').reset_index(drop=True)
    ev['role'] = 'train'
    ev.loc[ev.time >= TEST_FROM, 'role'] = 'test_time'
    ev.loc[(ev.time < TEST_FROM) & (ev.volcano == HOLDOUT_VOLCANO), 'role'] = 'test_volcano'

    rng = np.random.default_rng(seed)
    rest = ev[ev.role == 'train']
    for _, g in rest.groupby(['volcano', 'era'], sort=True):
        n = int(round(VAL_FRACTION * len(g)))
        if n:
            ev.loc[rng.choice(g.index.to_numpy(), n, replace=False), 'role'] = 'val'
    return ev


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(repo, 'splits', 'su_picker_v1.csv'))
    args = ap.parse_args()

    ev = assign_roles(event_table(read_su_picks(), nearest_volcano()))
    cols = ['orid', 'evid', 'time', 'volcano', 'era', 'n_picks', 'n_stations', 'role']
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ev[cols].to_csv(args.out, index=False)

    test = ev.loc[ev.role.str.startswith('test'), 'orid'].sort_values()
    commit = subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    meta = {
        'split_file': os.path.basename(args.out),
        'split_sha256': sha256(args.out),
        'test_orids_sha256': hashlib.sha256(
            '\n'.join(map(str, test)).encode()).hexdigest(),
        'su_picks_sha256': sha256(SU_PICKS),
        'volcano_stations_sha256': sha256(VOLCANO_STATIONS),
        'rules': {'first_year': FIRST_YEAR, 'test_from': str(TEST_FROM.date()),
                  'holdout_volcano': HOLDOUT_VOLCANO, 'val_fraction': VAL_FRACTION,
                  'seed': SEED, 'era_edges': ERA_EDGES},
        'counts': ev.role.value_counts().sort_index().to_dict(),
        'code_commit': commit,
        'frozen_on': pd.Timestamp.now().strftime('%Y-%m-%d'),
    }
    with open(args.out.replace('.csv', '.json'), 'w') as f:
        json.dump(meta, f, indent=2)
        f.write('\n')

    print(pd.crosstab(ev.volcano, ev.role, margins=True).to_string())
    print(pd.crosstab(ev.era, ev.role, margins=True).to_string())


if __name__ == '__main__':
    main()
