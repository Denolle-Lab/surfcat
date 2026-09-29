"""The su picker test set is frozen: these hashes must never change.

A failure here means splits/su_picker_v1.csv was edited or regenerated.
Restore it from git; a genuinely new split gets a new version file.
"""
import hashlib
import json
import os

import pandas as pd

SPLITS = os.path.join(os.path.dirname(__file__), '..', '..', 'splits')


def _meta():
    with open(os.path.join(SPLITS, 'su_picker_v1.json')) as f:
        return json.load(f)


def _split():
    return pd.read_csv(os.path.join(SPLITS, 'su_picker_v1.csv'))


def test_file_hash_matches_freeze():
    with open(os.path.join(SPLITS, 'su_picker_v1.csv'), 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == _meta()['split_sha256']


def test_test_orids_hash_matches_freeze():
    s = _split()
    test = s.loc[s.role.str.startswith('test'), 'orid'].sort_values()
    h = hashlib.sha256('\n'.join(map(str, test)).encode()).hexdigest()
    assert h == _meta()['test_orids_sha256']


def test_roles_follow_the_rules():
    s = _split()
    t = pd.to_datetime(s.time)
    assert s.orid.is_unique
    assert (s.role[t >= '2023-01-01'] == 'test_time').all()
    assert (s.role[(t < '2023-01-01') & (s.volcano == 'Mt_Hood')] == 'test_volcano').all()
    assert not s.loc[s.role.isin(['train', 'val']), 'volcano'].eq('Mt_Hood').any()
    assert (t.dt.year >= 2001).all()
