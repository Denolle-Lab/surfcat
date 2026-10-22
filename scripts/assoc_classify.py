"""What are the associated events no catalog explains ("other", section 27)? QuakeXNet on them.

sample    events of the recommended setup (v4 + GaMMA, the config section 27 chose on dev), all
          windows: a random 50 of the "other" events, and as a check on QuakeXNet itself up to 50
          each of the events matched to a PNSN su event, an ESEC event and a ComCat earthquake
          (assoc_eval.classify).
fetch     per event, every station with an associated pick: three components (HH > BH > EH),
          pick time -200 .. +200 s, PNWstore to 2022, EarthScope FDSN from 2023.
classify  QuakeXNet v3 (SeisBench "base", the classifier of Kharita et al.; labels eq, px, no, su;
          50 Hz, 100 s windows) as in PNW_Seismic_Event_Classification
          deep_learning/scripts/classify_events_quakexnet.py: annotate with a 10 s stride,
          5-sample moving average; station label = the class (eq / px / su) with the highest
          probability within the pick time +-60 s if it reaches 0.5, else noise. Event label =
          majority of its stations (ties: the higher summed probability).

Run: sample and fetch in the `surface` env; classify in seisbench-310 with the fork that has
QuakeXNet:
    PYTHONPATH=~/seisbench ~/miniconda3/envs/seisbench-310/bin/python scripts/assoc_classify.py classify
Out: data/assoc/qx/{events.csv, wf/<key>.mseed, stations.csv, classes.csv}
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assoc_eval import A, DST, classify, truth, ts  # noqa: E402

QX = os.path.join(A, 'qx')
ASSOC, MODEL = 'gamma', 'a4'
N_PER = 50
PRE = POST = 200
NEAR = 60
CLS = ['eq', 'px', 'su']


def sample(args):
    os.makedirs(QX, exist_ok=True)
    S = pd.read_csv(os.path.join(DST, 'summary.csv'))
    dev = S[(S.split == 'dev') & (S.other_per_day <= 30) & (S.assoc == ASSOC) & (S.model == MODEL)]
    cfg = dev.loc[(dev.esec_recall + dev.su_recall).idxmax(), 'cfg']
    G = pd.read_csv(os.path.join(A, 'groups.csv'))
    es, su, eq = truth()
    rows = []
    for g in G.group:
        E = pd.read_csv(os.path.join(A, 'out', ASSOC, MODEL, cfg, f'{g}.csv'))
        if not len(E):
            continue
        E['kind'] = classify(ts(E.time), g, eq, su, es)[0]
        rows.append(E.assign(group=g))
    E = pd.concat(rows, ignore_index=True)
    rng = np.random.default_rng(0)
    pick = [E[E.kind == k].sample(min(N_PER, int((E.kind == k).sum())), random_state=rng.integers(1 << 31))
            for k in ('other', 'su', 'esec', 'eq')]
    out = pd.concat(pick, ignore_index=True)
    out['key'] = [f'{r.group}_{pd.Timestamp(r.time).strftime("%Y%m%dT%H%M%S")}' for r in out.itertuples()]
    out.assign(assoc=ASSOC, model=MODEL, cfg=cfg).to_csv(os.path.join(QX, 'events.csv'), index=False)
    print(cfg, E.kind.value_counts().to_dict(), '-> sampled', out.kind.value_counts().to_dict())


def fetch(args):
    from obspy import Stream, UTCDateTime
    from obspy.clients.fdsn import Client
    from pnwstore.mseed import WaveformClient
    ev = pd.read_csv(os.path.join(QX, 'events.csv'))
    os.makedirs(os.path.join(QX, 'wf'), exist_ok=True)
    pnw, fdsn = WaveformClient(), Client('IRIS', timeout=300)
    for r in ev.itertuples():
        p = os.path.join(QX, 'wf', f'{r.key}.mseed')
        if os.path.exists(p):
            continue
        st = Stream()
        for tok in str(r.picks).split():
            sid, t = tok.split('@')
            net, sta = sid.split('.')
            t = UTCDateTime(t)
            t0, t1 = t - PRE, t + POST
            try:
                if t.year <= 2022:
                    day = UTCDateTime(t0.date)
                    while day < t1:
                        st += pnw.get_waveforms(network=net, station=sta, channel='?H?', starttime=max(t0, day),
                                                endtime=min(t1, day + 86400 - 0.001))
                        day += 86400
                else:
                    st += fdsn.get_waveforms(net, sta, '*', '?H?', t0, t1)
            except Exception:  # noqa: BLE001
                pass
        if len(st):
            for tr in st:
                tr.data = tr.data.astype(np.float64)
            st.merge(method=1, fill_value=0)
            st.write(p, format='MSEED')
        print(r.key, r.kind, len({tr.stats.station for tr in st}), 'stations', flush=True)


def classify_events(args):
    import seisbench.models as sbm
    import torch
    from obspy import UTCDateTime, read
    model = sbm.QuakeXNet.from_pretrained('base', version_str='3')
    if torch.cuda.is_available():
        model.cuda()
    ev = pd.read_csv(os.path.join(QX, 'events.csv'))
    srows, erows = [], []
    for r in ev.itertuples():
        p = os.path.join(QX, 'wf', f'{r.key}.mseed')
        if not os.path.exists(p):
            continue
        st = read(p)
        picks = {tok.split('@')[0]: UTCDateTime(tok.split('@')[1]) for tok in str(r.picks).split()}
        for sid, tp in picks.items():
            net, sta = sid.split('.')
            s = st.select(network=net, station=sta)
            band = next((b for b in ('HH', 'BH', 'EH') if len(s.select(channel=b + '?')) >= 3), None)
            if band is None:
                continue
            ann = model.annotate(s.select(channel=band + '?'), stride=500)
            score = {}
            for c in CLS:
                a = ann.select(channel=f'QuakeXNet_{c}')
                vals = []
                for tr in a:
                    x = np.convolve(np.pad(tr.data, 2, mode='edge'), np.ones(5) / 5, mode='valid')
                    tt = np.array([tr.stats.starttime + k * tr.stats.delta for k in range(len(x))])
                    near = np.array([abs(t - tp) <= NEAR for t in tt])
                    if near.any():
                        vals.append(float(x[near].max()))
                score[c] = max(vals) if vals else 0.0
            best = max(CLS, key=score.get)
            srows.append(dict(key=r.key, kind=r.kind, net=net, sta=sta, band=band, **{f'p_{c}': score[c] for c in CLS},
                              label=best if score[best] >= 0.5 else 'no'))
        q = pd.DataFrame([x for x in srows if x['key'] == r.key])
        if len(q):
            votes = q.label.value_counts()
            top = votes[votes == votes.max()].index.tolist()
            lab = top[0] if len(top) == 1 else max(top, key=lambda c: q[f'p_{c}'].sum() if c != 'no' else -1)
            erows.append(dict(key=r.key, group=r.group, time=r.time, kind=r.kind, n_sta=len(q), label=lab,
                              agree=float(votes.max() / len(q)), **{f'n_{c}': int((q.label == c).sum()) for c in CLS + ['no']}))
        print(r.key, r.kind, '->', erows[-1]['label'] if erows and erows[-1]['key'] == r.key else '-', flush=True)
    pd.DataFrame(srows).to_csv(os.path.join(QX, 'stations.csv'), index=False)
    E = pd.DataFrame(erows)
    E.to_csv(os.path.join(QX, 'classes.csv'), index=False)
    print(pd.crosstab(E.kind, E.label, margins=True).to_string())


if __name__ == '__main__':
    {'sample': sample, 'fetch': fetch, 'classify': classify_events}[sys.argv[1]](None)
