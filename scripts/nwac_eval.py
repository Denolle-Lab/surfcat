"""NWAC location test summary: one row per NWAC candidate (round 1: scripts/nwac_events.py,
round 2: scripts/nwac_wide.py), whether its signal was found, how sure the match is, and each
method's distance to the NWAC point (scripts/nwac_loc.py).

match     timed        time from the USGS (NWAC comments), a witness/trigger, Wes's catalog, or the
                       archived report; located
          timed, Wes remark  Wes time chosen among several by his side-of-mountain remark; located,
                       reported separately (the remark is itself a seismic guess)
          date window  only the date is known; detection only, not located: the identification test
                       (idtest rows of scripts/nwac_wide.py) finds the timed avalanches as the largest
                       detection in 2 of 5 one-day and 1 of 5 three-day windows
ref_seismic  records the USGS entered from seismic data alone (no photo): not an independent point.

    python scripts/nwac_eval.py
Out: data/nwac_loc/summary.csv
"""
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'nwac_loc')
METHODS = ['a4', 'a3', 'env_onset', 'enveloc', 'env_peak', 'env_centroid']
TIMED = ['USGS time', 'witnessed', 'Wes time', 'archive time']
ONSET = ['a4', 'a3', 'env_onset', 'enveloc']
HIT_S = 300


def candidates():
    r1 = pd.read_csv(os.path.join(OUT, 'detections.csv'))
    r1 = r1.assign(round=1, found=r1.det_ok, window_rule=np.where(r1.tier == 'A', 'USGS time', 'witnessed'),
                   peak_snr=r1.det_peak_snr, dur_s=r1.det_dur_s, dominance=np.nan, shared=False, wes_note=None)
    rows = [r1]
    p = os.path.join(OUT, 'wide', 'detections.csv')
    if os.path.exists(p):
        c = pd.read_csv(os.path.join(OUT, 'wide', 'candidates.csv'))
        d = pd.read_csv(p).merge(c, on=['eventid', 'volcano'], how='right')
        rows.append(d[d.source != 'idtest'].assign(round=2, found=d.start.notna() & (d.peak_snr >= 2.5)))
    return pd.concat(rows, ignore_index=True)


def idtest():
    """Timed round-1 avalanches searched as if only the date were known: is the largest detection the avalanche?"""
    p = os.path.join(OUT, 'wide', 'detections.csv')
    if not os.path.exists(p):
        return None
    c = pd.read_csv(os.path.join(OUT, 'wide', 'candidates.csv'), parse_dates=['true_start'])
    d = pd.read_csv(p, parse_dates=['start']).merge(c[c.source == 'idtest'], on=['eventid', 'volcano'])
    d['dt_s'] = (d.start - d.true_start).dt.total_seconds()
    d['hit'] = d.dt_s.abs() <= HIT_S
    return d[['eventid', 'window_rule', 'n_seg', 'n_ok', 'dt_s', 'dominance', 'hit']]


def main():
    c = candidates()
    av = pd.read_csv(os.path.join(REPO, 'data/reference/nwac/avalanches.csv')).set_index('id')
    c['ref_seismic'] = [bool(i in av.index and av.loc[i, 'organization'] == 'USGS' and av.loc[i, 'n_media'] == 0)
                        for i in c.nwac_id]
    c['match'] = np.where(c.window_rule.isin(TIMED), 'timed',
                          np.where(c.window_rule == 'Wes remark', 'timed, Wes remark', 'date window'))
    la = pd.read_csv(os.path.join(OUT, 'diag', 'locations_all.csv'))
    w = la.pivot_table(index='eventid', columns='method', values='err_km')
    for m in METHODS:
        c[f'{m}_km'] = [w.loc[e, m] if e in w.index and m in w.columns else np.nan for e in c.eventid]
    # median of the onset methods' own locations (as esec_combine 'median', which skips events with
    # env-loc only); one onset method -> its own location
    ev = pd.read_csv(os.path.join(OUT, 'events.csv')).set_index('eventid')
    on = la[la.method.isin(ONSET)]
    c['n_onset'] = [int((on.eventid == e).sum()) for e in c.eventid]
    med = {}
    for e, g in on.groupby('eventid'):
        lat0, lon0 = ev.loc[e, 'latitude'], ev.loc[e, 'longitude']
        x = (g.lon - lon0) * 111.32 * np.cos(np.radians(lat0))
        y = (g.lat - lat0) * 110.57
        med[e] = float(np.hypot(np.median(x), np.median(y)))
    c['onset_median_km'] = [med.get(e, np.nan) for e in c.eventid]
    cm = pd.read_csv(os.path.join(OUT, 'combine', 'locations.csv'))
    cm = cm[(cm.set == 'onset') & (cm.how == 'median')].set_index('eventid').err_km
    both = [e for e in cm.index if e in med]
    print('onset median vs esec_combine (km):', round(max(abs(cm[e] - med[e]) for e in both), 3) if both else '-')
    keep = ['eventid', 'round', 'volcano', 'name', 'd_size', 'trigger', 'window_rule', 'found', 'match', 'ref_seismic',
            'peak_snr', 'dur_s', 'dominance', 'shared', 'wes_note', 'n_onset', 'onset_median_km'] + [f'{m}_km' for m in METHODS]
    s = c[keep]
    s.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(s.drop(columns=['name', 'trigger', 'wes_note']).round(2).to_string())
    t = idtest()
    if t is not None:
        print('\nidentification test (largest detection within', HIT_S, 's of the known time):')
        print(t.round(2).to_string())
        print(t.groupby('window_rule').hit.agg(['sum', 'size']).to_string())
    ok = s[s.found & ~s.ref_seismic]
    print(f'\ncandidates {len(s)}, signal found {s.found.sum()}, located (onset median) {s.onset_median_km.notna().sum()}')
    for k, g in ok.groupby('match'):
        e = g.onset_median_km.dropna()
        print(f'{k:18s} found {len(g):3d}  located {len(e):3d}  median {e.median():5.2f} km  <=3 km {np.mean(e <= 3):.0%}  '
              f'>5 km {(e > 5).sum()}' if len(e) else f'{k:18s} found {len(g):3d}  located 0')


if __name__ == '__main__':
    main()
