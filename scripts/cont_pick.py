"""Run v4 and v3 (3-seed mean each) over continuous data around every ESEC event, for the
association test (dashboard section 27).

Windows: ESEC start +- 12 h; windows of events at the same volcano that overlap are merged into
one group. Stations: every station that returned Z data for any event of the group within 40 km
(data/esec_loc/waveform_audit.csv), i.e. the stations the location test could use.
Data: PNWstore (<= 2022), EarthScope FDSN (2023+), whole window per station, then 1 h chunks with
200 s padding through the same stitching as everywhere else (120 s windows, 20 s stride, 10 s
edges). v4: P with the E veto (E >= 0.5 within +-3 s), threshold 0.25; v3: threshold 0.063
(mean of the seed thresholds, as in section 19). Picks: peaks above threshold, >= 5 s apart.

Two stages, run together (pnwstore lives in `surface`, the model weights need seisbench >= 0.11):
    ~/miniconda3/envs/surface/bin/python scripts/cont_pick.py fetch
    PYTHONPATH=src ~/miniconda3/envs/seisbench-310/bin/python scripts/cont_pick.py
Out: data/assoc/{groups.csv, picks/<group>.csv, coverage.csv}; resumes per group.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from scipy.ndimage import maximum_filter1d

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402


REPO = L.REPO
OUT = os.path.join(REPO, 'data', 'assoc')
HALF = 12 * 3600
CHUNK, PAD = 3600, 200
SR = L.SR
VOLC = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959),
        'baker': (48.7768, -121.8144)}


def groups():
    ev = pd.read_csv(os.path.join(L.OUT, 'events.csv'), parse_dates=['start'])
    wa = pd.read_csv(os.path.join(L.OUT, 'waveform_audit.csv'))
    wa = wa[wa.returned & wa.has_z]
    ok = wa.groupby('eventid').sta.nunique()
    ev = ev[ev.eventid.isin(ok[ok >= L.MIN_STA].index)].copy()
    ev['volc'] = [min(VOLC, key=lambda v: np.hypot(r.latitude - VOLC[v][0], (r.longitude - VOLC[v][1]) * 0.68))
                  if min(np.hypot(r.latitude - VOLC[v][0], (r.longitude - VOLC[v][1]) * 0.68) for v in VOLC) < 0.3 else f'other{r.eventid}'
                  for r in ev.itertuples()]
    ev = ev.sort_values('start')
    rows, cur = [], None
    for r in ev.itertuples():
        t = UTCDateTime(r.start.to_pydatetime())
        if cur and cur['volc'] == r.volc and t - HALF <= cur['t1']:
            cur['t1'] = max(cur['t1'], t + HALF)
            cur['events'].append(r.eventid)
        else:
            if cur:
                rows.append(cur)
            cur = dict(volc=r.volc, t0=t - HALF, t1=t + HALF, events=[r.eventid])
    rows.append(cur)
    G = []
    for i, g in enumerate(rows):
        sta = wa[wa.eventid.isin(g['events'])][['net', 'sta']].drop_duplicates()
        G.append(dict(group=f'g{i:02d}', volc=g['volc'], t0=str(g['t0']), t1=str(g['t1']), hours=(g['t1'] - g['t0']) / 3600,
                      events=' '.join(map(str, g['events'])), n_sta=len(sta), stations=' '.join(f'{a}.{b}' for a, b in sta.values)))
    return pd.DataFrame(G)


def pnwstore_fetch(client, net, sta, t0, t1):
    """Day by day. Each request must end before the next midnight: pnwstore rejects a request that
    ends exactly at 00:00 of the next day (multi-day), which esec_fetch_waveforms.pnwstore_fetch hits."""
    st, day = Stream(), UTCDateTime(t0.date)
    while day < t1:
        try:
            st += client.get_waveforms(network=net, station=sta, channel='?H?',
                                       starttime=max(t0, day), endtime=min(t1, day + 86400 - 0.001))
        except Exception:  # noqa: BLE001
            pass
        day += 86400
    if len(st):
        st.merge(method=1, fill_value=None)
        st = st.split()
    return st


def fetch(net, sta, t0, t1, pnw, fdsn):
    if t0.year <= 2022:
        return pnwstore_fetch(pnw, net, sta, t0, t1)
    for k in range(3):
        try:
            st = fdsn.get_waveforms(net, sta, '*', '?H?', t0, t1)
            st.merge(method=1, fill_value=None)
            return st.split()
        except Exception as e:  # noqa: BLE001
            if 'No data' in str(e) or '204' in str(e):
                return Stream()
            time.sleep(5 * (k + 1))
    return Stream()


def fetch_main():
    """Stage 1 (`surface` env, has pnwstore): write each station's window to wf/<group>/<net>.<sta>.mseed."""
    from pnwstore.mseed import WaveformClient
    G = groups()
    G.to_csv(os.path.join(OUT, 'groups.csv'), index=False)
    print(G[['group', 'volc', 't0', 'hours', 'events', 'n_sta']].to_string(), flush=True)
    pnw, fdsn = WaveformClient(), Client('IRIS', timeout=600)
    for g in G.itertuples():
        if os.path.exists(os.path.join(OUT, 'picks', f'{g.group}.csv')):
            continue
        d = os.path.join(OUT, 'wf', g.group)
        os.makedirs(d, exist_ok=True)
        t0, t1 = UTCDateTime(g.t0), UTCDateTime(g.t1)
        for ns in g.stations.split():
            p = os.path.join(d, f'{ns}.mseed')
            if os.path.exists(p + '.done'):
                continue
            while sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(os.path.join(OUT, 'wf')) for f in fs) > 30e9:
                time.sleep(30)                                   # keep at most ~30 GB waiting for the picker
            net, sta = ns.split('.')
            st = fetch(net, sta, t0 - PAD, t1 + PAD, pnw, fdsn)
            st = st.select(channel='[HBE]H?')
            if len(st):
                for tr in st:
                    if isinstance(tr.data, np.ma.MaskedArray):
                        tr.data = tr.data.filled(0)
                st.write(p, format='MSEED')
            open(p + '.done', 'w').close()
            print('fetched', g.group, ns, len(st), flush=True)
        open(os.path.join(d, 'ALL.done'), 'w').close()


def main():
    """Stage 2 (`seisbench-310` env): pick every fetched station file, then delete it."""
    import torch  # noqa: F401
    from obspy import read
    from surfcat.pick.evaluate import RUNS, clip_stitch, picks
    from surfcat.pick.model import SuSpecPicker

    os.makedirs(os.path.join(OUT, 'picks'), exist_ok=True)
    while not os.path.exists(os.path.join(OUT, 'groups.csv')):
        time.sleep(10)
    G = pd.read_csv(os.path.join(OUT, 'groups.csv'))
    summ = pd.read_csv(os.path.join(REPO, 'data/qc/xvolc/summary.csv')).set_index('run')
    models = {k: [SuSpecPicker.load(os.path.join(RUNS, f'{k}_s{s}', 'best')).to('cuda').eval() for s in range(3)] for k in ('a4', 'a3')}
    thr = {k: float(summ.loc[[f'{k}_s{s}' for s in range(3)], 'thr'].mean()) for k in models}
    print('thresholds', thr, flush=True)
    cov_path = os.path.join(OUT, 'coverage.csv')
    cov = pd.read_csv(cov_path).to_dict('records') if os.path.exists(cov_path) else []
    shard, nshard = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARD', 1))
    cov_path = os.path.join(OUT, f'coverage_{shard}.csv') if nshard > 1 else cov_path
    cov = pd.read_csv(cov_path).to_dict('records') if os.path.exists(cov_path) else []
    for i, g in enumerate(G.itertuples()):
        dst = os.path.join(OUT, 'picks', f'{g.group}.csv')
        if os.path.exists(dst) or i % nshard != shard:
            continue
        d = os.path.join(OUT, 'wf', g.group)
        t0, t1 = UTCDateTime(g.t0), UTCDateTime(g.t1)
        rows, tic = [], time.time()
        for ns in g.stations.split():
            net, sta = ns.split('.')
            p = os.path.join(d, f'{ns}.mseed')
            while not os.path.exists(p + '.done'):
                time.sleep(10)
            st = read(p) if os.path.exists(p) else Stream()
            n = int(round((t1 - t0 + 2 * PAD) * SR))
            X = L.to_arrays(st, t0 - PAD, n) if len(st) else {}
            x = X.get((net, sta))
            del st
            if x is None:
                cov.append(dict(group=g.group, net=net, sta=sta, z_hours=0.0))
            else:
                cov.append(dict(group=g.group, net=net, sta=sta, z_hours=float((x[0, PAD * SR:n - PAD * SR] != 0).mean() * (t1 - t0) / 3600)))
                c = 0
                while c < (t1 - t0):
                    lo = int(c * SR)                       # chunk core = [lo + PAD, lo + PAD + CHUNK) in x
                    hi = min(lo + int((CHUNK + 2 * PAD) * SR), n)
                    xc = x[:, lo:hi]
                    if np.any(xc[0]) and xc.shape[1] >= 12000:
                        for k, ms in models.items():
                            cls = (0, 2) if k == 'a4' else (0,)
                            pe = np.mean([clip_stitch(m, xc, 'cuda', classes=cls) for m in ms], axis=0)
                            pr = pe[0]
                            if k == 'a4':
                                pr = np.where(maximum_filter1d(pe[1], size=6 * SR + 1) >= 0.5, 0.0, pr)
                            at = picks(pr, thr[k], 5 * SR)
                            core = (at >= PAD * SR) & (at < (PAD + CHUNK) * SR)
                            for j in at[core]:
                                rows.append(dict(model=k, net=net, sta=sta, time=str(t0 - PAD + (lo + j) / SR), p=round(float(pr[j]), 3)))
                    c += CHUNK
            if os.path.exists(p):
                os.remove(p)
            print(g.group, ns, len(rows), f'{time.time() - tic:.0f}s', flush=True)
        pd.DataFrame(rows, columns=['model', 'net', 'sta', 'time', 'p']).to_csv(dst, index=False)
        pd.DataFrame(cov).to_csv(cov_path, index=False)
        print('done', g.group, len(rows), f'{time.time() - tic:.0f}s', flush=True)


if __name__ == '__main__':
    fetch_main() if sys.argv[1:] == ['fetch'] else main()
