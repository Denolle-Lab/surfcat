"""Run v4 (3-seed mean) over a whole year of continuous data at Mt Rainier, for the label-free
validation of the QuakeXNet catalog (QuakeXNet vs our picker, null test, station corrections).

Stations: the 35 QuakeXNet Rainier stations (~/pnw_seismic_event_detection/src/mt_rainier_stations.json),
so both catalogs see the same network. Data: PNWstore, one UTC day per station plus PAD on each side,
then the same 1 h chunk / stitching / v4 picking as scripts/cont_pick.py (P with the E veto, threshold
= mean of the seed thresholds, peaks >= 5 s apart).

Two stages, run together (pnwstore lives in `surface`, the model weights need seisbench >= 0.11):
    YEAR=2022 NFETCH=12 ~/miniconda3/envs/surface/bin/python scripts/year_pick.py fetch
    YEAR=2022 SHARD=i NSHARD=n PYTHONPATH=src ~/miniconda3/envs/seisbench-310/bin/python scripts/year_pick.py
Out: data/year/<YEAR>/{picks/<day>.csv, coverage/<day>.csv}; resumes per day. Waveforms are deleted
once picked; the fetcher pauses while more than CAP bytes wait on disk.
"""
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime
from scipy.ndimage import maximum_filter1d

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402
from cont_pick import CHUNK, PAD, pnwstore_fetch  # noqa: E402

YEAR = int(os.environ.get('YEAR', 2022))
OUT = os.path.join(L.REPO, 'data', 'year', str(YEAR))
WF = os.path.join(OUT, 'wf')
CAP = 20e9
SR = L.SR
STATIONS = os.path.expanduser('~/pnw_seismic_event_detection/src/mt_rainier_stations.json')


def stations():
    return [(s['net'], s['sta']) for s in json.load(open(STATIONS))]


def days():
    d0, d1 = UTCDateTime(YEAR, 1, 1), UTCDateTime(YEAR + 1, 1, 1)
    out, d = [], d0
    while d < d1:
        out.append(d)
        d += 86400
    if os.environ.get('DAYS'):                             # e.g. DAYS=2022-07-01,2022-07-02 for a test
        keep = set(os.environ['DAYS'].split(','))
        out = [d for d in out if d.strftime('%Y-%m-%d') in keep]
    return out


def wf_bytes():
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(WF) for f in fs)


_pnw = None


def fetch_one(args):
    global _pnw
    day, net, sta = args
    if _pnw is None:
        from pnwstore.mseed import WaveformClient
        _pnw = WaveformClient()
    d = os.path.join(WF, day.strftime('%Y-%m-%d'))
    p = os.path.join(d, f'{net}.{sta}.mseed')
    if os.path.exists(p + '.done'):
        return
    st = pnwstore_fetch(_pnw, net, sta, day - PAD, day + 86400 + PAD)
    st = st.select(channel='[HBE]H?')
    if len(st):
        for tr in st:
            if isinstance(tr.data, np.ma.MaskedArray):
                tr.data = tr.data.filled(0)
        st.write(p, format='MSEED')
    open(p + '.done', 'w').close()


def fetch_main():
    """Stage 1 (`surface` env): day by day, all stations of a day in parallel."""
    S = stations()
    with Pool(int(os.environ.get('NFETCH', 12))) as pool:
        for day in days():
            tag = day.strftime('%Y-%m-%d')
            if os.path.exists(os.path.join(OUT, 'picks', f'{tag}.csv')):
                continue
            while wf_bytes() > CAP:
                time.sleep(30)
            os.makedirs(os.path.join(WF, tag), exist_ok=True)
            tic = time.time()
            pool.map(fetch_one, [(day, n, s) for n, s in S])
            open(os.path.join(WF, tag, 'ALL.done'), 'w').close()
            print('fetched', tag, f'{time.time() - tic:.0f}s', f'{wf_bytes() / 1e9:.1f} GB waiting', flush=True)


def main():
    """Stage 2 (`seisbench-310` env): pick every fetched station-day, then delete it."""
    import torch  # noqa: F401
    from obspy import read
    from surfcat.pick.evaluate import RUNS, clip_stitch, picks
    from surfcat.pick.model import SuSpecPicker

    for sub in ('picks', 'coverage'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    summ = pd.read_csv(os.path.join(L.REPO, 'data/qc/xvolc/summary.csv')).set_index('run')
    ms = [SuSpecPicker.load(os.path.join(RUNS, f'a4_s{s}', 'best')).to('cuda').eval() for s in range(3)]
    thr = float(summ.loc[[f'a4_s{s}' for s in range(3)], 'thr'].mean())
    shard, nshard = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARD', 1))
    S = stations()
    print('threshold', thr, 'shard', shard, nshard, flush=True)
    for i, day in enumerate(days()):
        tag = day.strftime('%Y-%m-%d')
        dst = os.path.join(OUT, 'picks', f'{tag}.csv')
        if os.path.exists(dst) or i % nshard != shard:
            continue
        d = os.path.join(WF, tag)
        while not os.path.exists(os.path.join(d, 'ALL.done')):
            time.sleep(10)
        rows, cov, tic = [], [], time.time()
        t0, n = day - PAD, int(round((86400 + 2 * PAD) * SR))
        for net, sta in S:
            p = os.path.join(d, f'{net}.{sta}.mseed')
            st = read(p) if os.path.exists(p) else Stream()
            x = L.to_arrays(st, t0, n).get((net, sta)) if len(st) else None
            del st
            if x is None:
                cov.append(dict(net=net, sta=sta, z_hours=0.0))
            else:
                cov.append(dict(net=net, sta=sta, z_hours=float((x[0, PAD * SR:n - PAD * SR] != 0).mean() * 24)))
                c = 0
                while c < 86400:
                    lo = int(c * SR)                       # chunk core = [lo + PAD, lo + PAD + CHUNK) in x
                    hi = min(lo + int((CHUNK + 2 * PAD) * SR), n)
                    xc = x[:, lo:hi]
                    if np.any(xc[0]) and xc.shape[1] >= 12000:
                        pe = np.mean([clip_stitch(m, xc, 'cuda', classes=(0, 2)) for m in ms], axis=0)
                        pr = np.where(maximum_filter1d(pe[1], size=6 * SR + 1) >= 0.5, 0.0, pe[0])
                        at = picks(pr, thr, 5 * SR)
                        core = (at >= PAD * SR) & (at < (PAD + CHUNK) * SR)
                        for j in at[core]:
                            rows.append(dict(net=net, sta=sta, time=str(t0 + (lo + j) / SR), p=round(float(pr[j]), 3)))
                    c += CHUNK
            if os.path.exists(p):
                os.remove(p)
        pd.DataFrame(cov).to_csv(os.path.join(OUT, 'coverage', f'{tag}.csv'), index=False)
        pd.DataFrame(rows, columns=['net', 'sta', 'time', 'p']).to_csv(dst, index=False)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)
        print('done', tag, len(rows), 'picks', sum(c['z_hours'] > 0 for c in cov), 'stations', f'{time.time() - tic:.0f}s', flush=True)


if __name__ == '__main__':
    fetch_main() if sys.argv[1:] == ['fetch'] else main()
