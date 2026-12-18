"""Why does our year catalog match only ~12% of the QuakeXNet (v2) events? Threshold / model sweep on a
sample of 2022 days.

The year run (year_pick.py) kept only v4 picks above 0.25 (P with the E veto) and deleted the
waveforms, so here the sample days are fetched again and picked with a low floor (0.02), keeping
three pick sets per station:
  a4    v4 (3-seed mean), P with the E veto (as the year run)
  a4nv  v4, P without the E veto
  a3    v3 (3-seed mean), P
Then for every set and threshold: picks above it -> GaMMA (same config as the year run) on the real
picks and one time-shift null -> match with QX v2 (year_compare.py window) and pick support.

Stages:
    DAYS=... ~/miniconda3/envs/surface/bin/python scripts/year_thr.py fetch
    DAYS=... SHARD=i NSHARD=n PYTHONPATH=src ~/miniconda3/envs/seisbench-310/bin/python scripts/year_thr.py pick
    ~/miniconda3/envs/assoc/bin/python scripts/year_thr.py assoc
    QXCAT=v2 ~/miniconda3/envs/surface/bin/python scripts/year_thr.py compare
Out: data/year/<YEAR>/thr/{picks/<set>/<day>.csv, runs/<set>_<thr>/..., summary.csv}
"""
import glob
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402

YEAR = int(os.environ.get('YEAR', 2022))
THR = os.path.join(L.REPO, 'data', 'year', str(YEAR), 'thr')
SR = L.SR
FLOOR = 0.02
SETS = ('a4', 'a4nv', 'a3')
GRID = {'a4': [0.05, 0.1, 0.15, 0.25, 0.35, 0.5], 'a4nv': [0.05, 0.1, 0.15, 0.25, 0.35, 0.5],
        'a3': [0.02, 0.04, 0.063, 0.1, 0.2, 0.35]}
DAYS = os.environ.get('DAYS', ','.join(f'2022-{m:02d}-15' for m in range(1, 13)))
os.environ['DAYS'] = DAYS


def year_pick():
    """year_pick.py (needs obspy, so not imported in the `assoc` env), with its waveform dir moved here."""
    import year_pick as YP
    YP.WF = os.path.join(THR, 'wf')
    return YP


def fetch_main():
    YP = year_pick()
    with Pool(int(os.environ.get('NFETCH', 12))) as pool:
        for day in YP.days():
            tag = day.strftime('%Y-%m-%d')
            if all(os.path.exists(os.path.join(THR, 'picks', s, f'{tag}.csv')) for s in SETS):
                continue
            os.makedirs(os.path.join(YP.WF, tag), exist_ok=True)
            tic = time.time()
            pool.map(YP.fetch_one, [(day, n, s) for n, s in YP.stations()])
            open(os.path.join(YP.WF, tag, 'ALL.done'), 'w').close()
            print('fetched', tag, f'{time.time() - tic:.0f}s', flush=True)


def pick_main():
    import torch  # noqa: F401
    from cont_pick import CHUNK, PAD
    from obspy import Stream, read
    from surfcat.pick.evaluate import RUNS, clip_stitch, picks
    from surfcat.pick.model import SuSpecPicker

    YP = year_pick()
    for s in SETS:
        os.makedirs(os.path.join(THR, 'picks', s), exist_ok=True)
    models = {k: [SuSpecPicker.load(os.path.join(RUNS, f'{k}_s{s}', 'best')).to('cuda').eval() for s in range(3)]
              for k in ('a4', 'a3')}
    shard, nshard = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARD', 1))
    for i, day in enumerate(YP.days()):
        tag = day.strftime('%Y-%m-%d')
        if i % nshard != shard or os.path.exists(os.path.join(THR, 'picks', SETS[-1], f'{tag}.csv')):
            continue
        d = os.path.join(YP.WF, tag)
        while not os.path.exists(os.path.join(d, 'ALL.done')):
            time.sleep(10)
        rows, tic = {s: [] for s in SETS}, time.time()
        t0, n = day - PAD, int(round((86400 + 2 * PAD) * SR))
        for net, sta in YP.stations():
            p = os.path.join(d, f'{net}.{sta}.mseed')
            st = read(p) if os.path.exists(p) else Stream()
            x = L.to_arrays(st, t0, n).get((net, sta)) if len(st) else None
            del st
            if x is None:
                continue
            c = 0
            while c < 86400:
                lo = int(c * SR)
                hi = min(lo + int((CHUNK + 2 * PAD) * SR), n)
                xc = x[:, lo:hi]
                if np.any(xc[0]) and xc.shape[1] >= 12000:
                    pe = np.mean([clip_stitch(m, xc, 'cuda', classes=(0, 2)) for m in models['a4']], axis=0)
                    p3 = np.mean([clip_stitch(m, xc, 'cuda', classes=(0,)) for m in models['a3']], axis=0)[0]
                    veto = maximum_filter1d(pe[1], size=6 * SR + 1) >= 0.5
                    for s, pr in (('a4', np.where(veto, 0.0, pe[0])), ('a4nv', pe[0]), ('a3', p3)):
                        at = picks(pr, FLOOR, 5 * SR)
                        core = (at >= PAD * SR) & (at < (PAD + CHUNK) * SR)
                        for j in at[core]:
                            rows[s].append(dict(net=net, sta=sta, time=str(t0 + (lo + j) / SR), p=round(float(pr[j]), 3)))
                c += CHUNK
        for s in SETS:
            pd.DataFrame(rows[s], columns=['net', 'sta', 'time', 'p']).to_csv(os.path.join(THR, 'picks', s, f'{tag}.csv'), index=False)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)
        print('done', tag, {s: len(r) for s, r in rows.items()}, f'{time.time() - tic:.0f}s', flush=True)


def runs():
    return [(s, t) for s in SETS for t in GRID[s]]


def run_dir(s, t):
    return os.path.join(THR, 'runs', f'{s}_{t:g}')


def assoc_one(args):
    import year_assoc as YA
    s, t, f, kind = args
    YA.OUT = run_dir(s, t)
    YA.assoc_day((os.path.join(YA.OUT, 'picks', os.path.basename(f)), kind))


def assoc_main():
    jobs = []
    for s, t in runs():
        for sub in ('picks', 'assoc/real', 'assoc/null1'):
            os.makedirs(os.path.join(run_dir(s, t), sub), exist_ok=True)
        for f in sorted(glob.glob(os.path.join(THR, 'picks', s, '*.csv'))):
            p = pd.read_csv(f)
            p[p.p >= t].to_csv(os.path.join(run_dir(s, t), 'picks', os.path.basename(f)), index=False)
            jobs += [(s, t, f, 'real'), (s, t, f, 'null1')]
    with Pool(int(os.environ.get('NPROC', 24))) as pool:
        for i, _ in enumerate(pool.imap_unordered(assoc_one, jobs)):
            if i % 50 == 0:
                print('assoc', i, '/', len(jobs), flush=True)


def compare_main():
    import year_compare as YC

    days = sorted(os.path.basename(f)[:10] for f in glob.glob(os.path.join(THR, 'picks', SETS[-1], '*.csv')))
    q = YC.load_qx()
    q = q[pd.to_datetime(q.t, unit='s').dt.strftime('%Y-%m-%d').isin(days)].reset_index(drop=True)
    sh = q[['t', 'stations']].sample(min(3000, len(q)), random_state=0).assign(t=lambda d: d.t + 3 * 3600).reset_index(drop=True)
    rows = []

    def ev(kind):
        fs = [os.path.join(YC.OUT, 'assoc', kind, f'{d}.csv') for d in days]
        e = pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 1], ignore_index=True)
        e['t'] = pd.to_datetime(e.time, utc=True, format='mixed').astype('int64') / 1e9
        e['good'] = False
        return e

    for s, t in runs():
        YC.OUT = run_dir(s, t)
        p = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(YC.OUT, 'picks', '*.csv'))])
        e, qm = YC.match(ev('real'), q)
        en, _ = YC.match(ev('null1'), q)
        qm['n_ourpick'] = YC.pick_support(qm)
        ns = YC.pick_support(sh)
        r = dict(set=s, thr=t, picks_per_sta_h=len(p) / p.sta.nunique() / (24 * len(days)),
                 ours_per_day=len(e) / len(days), null_per_day=len(en) / len(days),
                 ours_matched=(e.qx >= 0).mean(), null_matched=(en.qx >= 0).mean(),
                 qx_matched=qm.matched.mean(), qx_support4=(qm.n_ourpick >= 4).mean(), chance_support4=np.mean(ns >= 4))
        for c, g in qm.groupby('most_common_class'):
            r[f'qx_{c}'] = g.matched.mean()
        for c, g in qm.groupby('n_bin', observed=True):
            r[f'qx_n{c}'] = g.matched.mean()
        r['qx_hiconf'] = qm.matched[qm.high_confidence].mean()
        rows.append(r)
        print(pd.Series(r).to_dict(), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(THR, 'summary.csv'), index=False)
    print(f'{len(days)} days, {len(q)} QX events {q.most_common_class.value_counts().to_dict()}')
    pd.set_option('display.width', 250)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    {'fetch': fetch_main, 'pick': pick_main, 'assoc': assoc_main, 'compare': compare_main}[sys.argv[1]]()
