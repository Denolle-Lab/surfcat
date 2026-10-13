"""Review package for Marine (12 Oct item 3): su events our checks say may be mislabelled.

Categories (an event goes in the first one it matches):
  1_explosion            orid 3214388 = ComCat explosion uw61898676 (eqcheck, 9 Oct)
  2_likely_earthquake    orids 1361143, 862353 (eqcheck: impulsive, QuakeXNet eq)
  3_eqlike_su            events with a train/dev trace where locked v4 has E >= 0.5 at the
                         analyst onset (data/qc/eq_like/eq_like.csv, flag; 168 traces)
  4_timing_miss          events with a dev/test trace whose v4 pick is 2-3 s from the
                         analyst pick (data/qc/v4_eval/misses.csv, early/late; 62 traces)

One figure per event:
  top    record section, every trace of the event in the dataset (any split), Z 1-20 Hz,
         time from the earliest analyst pick; flagged traces red; blue tick = analyst pick
  below  per flagged trace (up to MAX_DETAIL): 3-comp 1-20 Hz, Z spectrogram 0-40 Hz,
         v4 P (after veto) and E; green = analyst pick, triangle = v4 pick(s)
QuakeXNet (2D, esec_exp weights) probabilities for every trace, windows whose first
10-40 s contain the pick (as in su_eqlike_check.py).

Out: ~/su_review_2026-10-13/{README.txt, events.csv, traces.csv, <category>/*.png} + .zip
"""
import os
import shutil
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import obspy
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt, spectrogram

sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_eq_like import clip_pe
from su_eqlike_check import MODELS, QuakeXNet, qxn_probs
from su_v4_eval import CKPT, RUN, THR, vet
from surfcat.pick.evaluate import RUNS, SR, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import EXCLUDE_LATE, REPO, load_dataset

OUT = os.path.expanduser('~/su_review_2026-10-13')
SOS = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')
MAX_DETAIL = 4
CATS = {'1_explosion': 'ComCat explosion (uw61898676), catalogued as su',
        '2_likely_earthquake': 'impulsive, QuakeXNet says earthquake at all stations',
        '3_eqlike_su': 'picker earthquake output E >= 0.5 at the su onset',
        '4_timing_miss': 'picker onset 2-3 s from the analyst pick'}
NOTES = {3214388: 'ComCat uw61898676 explosion M1.55 near Summitview/Yakima, 85 km from Rainier; moveout 5.8 km/s; catalog S picks',
         1361143: 'Rainier summit 2013; short (~5 s), impulsive, 5-20 Hz; QuakeXNet eq 0.85-0.97 at all 4 stations; VT or icequake?',
         862353: 'MSH 2003, 1 station; impulsive 10-30 Hz, gone in ~10 s; QuakeXNet eq 0.86; spike 1.5 s before pick'}


def pick_times(p):
    return picks(p, THR, 5 * SR)


def detail(fig, gs, x, md, row, lab, pre, post):
    fi = float(md['trace_first_arrival_sample'])
    lo, hi = int(max(fi - pre * SR, 0)), int(min(fi + post * SR, x.shape[-1]))
    t = (np.arange(lo, hi) - fi) / SR
    a0 = fig.add_subplot(gs[0])
    for c, (name, col) in enumerate([('Z', 'k'), ('N', 'tab:purple'), ('E', 'tab:orange')]):
        if np.any(x[c]):
            y = sosfiltfilt(SOS, x[c].astype(float))[lo:hi]
            a0.plot(t, y / (np.abs(y).max() + 1e-12) - 2.2 * c, color=col, lw=0.4)
            a0.text(t[0], -2.2 * c + 0.55, name, fontsize=7, color=col)
    a0.set_yticks([])
    a0.set_title(lab, fontsize=8, loc='left')
    a1 = fig.add_subplot(gs[1], sharex=a0)
    f, ts, S = spectrogram(x[0, lo:hi].astype(float), SR, nperseg=128, noverlap=118)
    k = f <= 40
    L = 10 * np.log10(S[k] + 1e-20)
    a1.pcolormesh(ts + t[0], f[k], L, shading='auto', cmap='magma', vmin=np.percentile(L, 20))
    a1.set_ylabel('Z Hz', fontsize=7)
    a2 = fig.add_subplot(gs[2], sharex=a0)
    a2.plot(t, row['P'][lo:hi], color='tab:blue', lw=0.9, label='su P (after E veto)')
    a2.plot(t, row['E'][lo:hi], color='tab:red', lw=0.8, label='earthquake E')
    a2.axhline(THR, color='gray', ls=':', lw=0.7)
    a2.set_ylim(0, 1.05)
    a2.legend(fontsize=6, loc='upper right', ncol=2)
    a2.set_xlabel('s from analyst pick', fontsize=7)
    for pk in row['picks']:
        if lo <= pk < hi:
            a2.plot((pk - fi) / SR, 1.0, 'v', color='tab:blue', ms=6)
            a0.axvline((pk - fi) / SR, color='tab:blue', ls='--', lw=0.8)
    for a in (a0, a1, a2):
        a.axvline(0, color='lime', lw=1)
        a.tick_params(labelsize=6)
    plt.setp(a0.get_xticklabels(), visible=False)
    plt.setp(a1.get_xticklabels(), visible=False)


def event_figure(ev, rows, X, cat, path):
    rows = sorted(rows, key=lambda r: r['pick_time'])
    t0 = min(r['pick_time'] for r in rows)
    flag = [r for r in rows if r['flagged']][:MAX_DETAIL]
    timing = cat == '4_timing_miss'
    pre, post = (15, 25) if timing else (20, 60)
    nrec = len(rows)
    hts = [max(2.4, 0.42 * nrec)] + [1.3, 1.1, 0.8] * len(flag)
    fig = plt.figure(figsize=(14, sum(hts) + 1.2))
    gs = fig.add_gridspec(len(hts), 1, height_ratios=hts, hspace=0.3)
    a = fig.add_subplot(gs[0])
    for k, r in enumerate(rows):
        x = X[r['trace_name']][0]
        lag = (r['pick_time'] - t0).total_seconds()
        fi = float(r['fi'])
        i0, i1 = int(fi - (20 + lag) * SR), int(fi + (80 - lag) * SR)
        seg = sosfiltfilt(SOS, x[0].astype(float))[max(i0, 0):i1]
        tt = np.arange(max(i0, 0), max(i0, 0) + len(seg)) / SR - fi / SR + lag
        a.plot(tt, k + 0.42 * seg / (np.abs(seg).max() + 1e-12), lw=0.45, color='tab:red' if r['flagged'] else 'k')
        a.plot([lag, lag], [k - .42, k + .42], color='tab:blue', lw=1.3)
        a.text(81, k, f"{r['station']} {r['channel']} {r['n_comp']}C {r['split']}  E {r['e_onset']:.2f}  "
                      f"QXN eq {r['qxn_eq']:.2f} su {r['qxn_su']:.2f} px {r['qxn_px']:.2f}", fontsize=6.5, va='center')
    a.set_xlim(-20, 80)
    a.set_yticks([])
    a.tick_params(labelsize=7)
    note = NOTES.get(ev['source_id'], '')
    fig.suptitle(f"[{cat}] orid {ev['source_id']}  evid {ev['evid']}  {ev['volcano']}  {t0:%Y-%m-%d %H:%M:%S}\n"
                 f"{CATS[cat]}   |   top: Z 1-20 Hz, s from earliest analyst pick" + (f"\n{note}" if note else ''), fontsize=9, y=0.995)
    for j, r in enumerate(flag):
        x, md = X[r['trace_name']]
        detail(fig, gs[1 + 3 * j:4 + 3 * j].subgridspec(3, 1, height_ratios=[1.3, 1.1, 0.8], hspace=0.15),
               x, md, r, f"{r['station']} {r['channel']} ({r['n_comp']}C, {r['split']})  analyst pick {r['pick_time']:%H:%M:%S}"
               f"   v4 pick vs analyst: {r['offset_s']}", pre, post)
    fig.subplots_adjust(top=1 - 0.75 / (sum(hts) + 1.2), bottom=0.03, left=0.04, right=0.7)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    data = load_dataset(exclude=EXCLUDE_LATE, cache='full')
    meta = data.metadata
    pos = pd.Series(meta.index, index=meta.trace_name)
    eql = pd.read_csv(os.path.join(REPO, 'data/qc/eq_like/eq_like.csv'))
    mis = pd.read_csv(os.path.join(REPO, 'data/qc/v4_eval/misses.csv'))
    sid = meta.set_index('trace_name').source_id
    flagged = {}                                  # source_id -> category, flagged trace names
    for s in (3214388,):
        flagged[s] = ('1_explosion', set(meta.trace_name[meta.source_id == s]))
    for s in (1361143, 862353):
        flagged[s] = ('2_likely_earthquake', set(meta.trace_name[meta.source_id == s]))
    for cat, names in (('3_eqlike_su', eql.trace_name[eql.flag]),
                       ('4_timing_miss', mis.trace_name[mis.miss_type.isin(['early', 'late'])])):
        for n in names:
            s = int(sid[n])
            if s not in flagged:
                flagged[s] = (cat, set())
            if flagged[s][0] == cat:
                flagged[s][1].add(n)
    print({c: sum(v[0] == c for v in flagged.values()) for c in CATS}, flush=True)

    model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to('cuda').eval()
    qxn = QuakeXNet()
    qxn.load_state_dict(torch.load(MODELS['qxn_esec_exp'], map_location='cpu'))
    qxn.eval()
    qmod = {'q': qxn}
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for c in CATS:
        os.makedirs(os.path.join(OUT, c))
    mis_off = mis.set_index('trace_name').offset_s
    trows, erows = [], []
    items = sorted(flagged.items(), key=lambda kv: (kv[1][0], kv[0]))
    if len(sys.argv) > 1:                         # smoke test: first event of each category
        items = [next(kv for kv in items if kv[1][0] == c) for c in CATS]
    for n_ev, (s, (cat, fl)) in enumerate(items):
        ev_meta = meta[meta.source_id == s]
        X, rows = {}, []
        for i in ev_meta.index:
            x, md = data.get_sample(int(i))
            r0 = meta.loc[i]
            pe = clip_pe(model, x, 'cuda')
            p = vet(pe)
            fi = float(md['trace_first_arrival_sample'])
            pk = pick_times(p)
            near = pk[np.abs(pk - fi) <= 5 * SR] if len(pk) else pk
            comps = [c for c in 'ZNE' if c in str(r0.trace_components)]
            q = qxn_probs(qmod, x[['ZNE'.index(c) for c in comps]].astype(np.float64), comps,
                          obspy.UTCDateTime(r0.trace_start_time))
            w = slice(int(fi - SR), int(fi + 3 * SR))
            r = dict(trace_name=r0.trace_name, source_id=s, station=f'{r0.station_network_code}.{r0.station_code}',
                     channel=r0.station_channel_code, n_comp=len(comps), split=r0.split,
                     pick_time=pd.Timestamp(r0.trace_first_arrival_time), fi=fi, flagged=r0.trace_name in fl,
                     e_onset=float(pe[1][w].max()), p_onset=float(p[w].max()),
                     offset_s=(f'{(near[np.argmin(np.abs(near - fi))] - fi) / SR:+.1f} s' if len(near) else 'none'),
                     qxn_eq=q['q_eq'], qxn_su=q['q_su'], qxn_px=q['q_px'], qxn_no=q['q_no'],
                     P=p, E=pe[1], picks=pk)
            X[r0.trace_name] = (x, md)
            rows.append(r)
        ev = dict(source_id=s, evid=ev_meta.source_evid.iloc[0], volcano=ev_meta.source_volcano.iloc[0])
        t0 = min(r['pick_time'] for r in rows)
        fname = f"{t0:%Y%m%d_%H%M%S}_{ev['volcano']}_orid{s}.png"
        event_figure(ev, rows, X, cat, os.path.join(OUT, cat, fname))
        fr = [r for r in rows if r['flagged']]
        erows.append(dict(category=cat, figure=f'{cat}/{fname}', orid=s, evid=ev['evid'], volcano=ev['volcano'],
                          first_pick=f'{t0:%Y-%m-%d %H:%M:%S}', n_stations=len(rows), n_flagged=len(fr),
                          flagged_stations=' '.join(r['station'] for r in fr),
                          max_E_flagged=round(max(r['e_onset'] for r in fr), 2),
                          mean_qxn_eq=round(np.nanmean([r['qxn_eq'] for r in rows]), 2),
                          mean_qxn_su=round(np.nanmean([r['qxn_su'] for r in rows]), 2),
                          timing_offsets=' '.join(r['offset_s'] for r in fr) if cat == '4_timing_miss' else '',
                          our_note=NOTES.get(s, ''), marine_verdict='', corrected_pick='', comment=''))
        trows += [{k: v for k, v in r.items() if k not in ('P', 'E', 'picks', 'fi')} | dict(category=cat) for r in rows]
        if n_ev % 10 == 0:
            print('event', n_ev, len(flagged), flush=True)

    ev = pd.DataFrame(erows)
    # eq-like events: most earthquake-like (QuakeXNet) first, as a rank prefix on the file name
    e3 = ev[ev.category == '3_eqlike_su'].sort_values('mean_qxn_eq', ascending=False)
    for rank, (i, r) in enumerate(e3.iterrows(), 1):
        new = f"3_eqlike_su/{rank:03d}_qxn-eq{r.mean_qxn_eq:.2f}_{os.path.basename(r.figure)}"
        os.rename(os.path.join(OUT, r.figure), os.path.join(OUT, new))
        ev.loc[i, 'figure'] = new
    ev = ev.sort_values(['category', 'figure'])
    ev.to_csv(os.path.join(OUT, 'events.csv'), index=False)
    tr = pd.DataFrame(trows)
    for c in ('e_onset', 'p_onset', 'qxn_eq', 'qxn_su', 'qxn_px', 'qxn_no'):
        tr[c] = tr[c].round(3)
    tr.to_csv(os.path.join(OUT, 'traces.csv'), index=False)
    counts = ev.groupby('category').agg(events=('orid', 'size'), flagged=('n_flagged', 'sum'))
    readme = textwrap.dedent(f'''\
        SU picker: events to review before anything goes to PNSN  (13 Oct 2026)

        Each PNG is one su event (PNSN orid). Folders:
        ''') + '\n'.join(f'  {c:<22} {CATS[c]}  ({counts.loc[c, "events"]} events, {counts.loc[c, "flagged"]} flagged traces)'
                         for c in CATS if c in counts.index) + textwrap.dedent('''

        How to read a figure
          Top panel: every station of the event we have, vertical 1-20 Hz, aligned in time
            (0 = earliest analyst pick). Blue tick = analyst su pick. Red traces = the ones flagged.
            Right-hand labels: split, picker E (earthquake probability) at the onset, and
            QuakeXNet (PNW classifier) probabilities eq / su / px (explosion).
          3_eqlike_su files are numbered from most to least earthquake-like by mean QuakeXNet eq
            over the event's stations (in the file name), so the strongest candidates come first.
          Below, for each flagged trace (max 4): Z/N/E 1-20 Hz, Z spectrogram 0-40 Hz, and the
            picker output (blue = su P, red = earthquake E). Green line = analyst pick;
            blue triangles / dashed = picker picks. Timing misses are zoomed to -15..+25 s.

        Picker = locked v4 (threshold 0.4, E veto 0.5), the model that produced these lists.
        QuakeXNet: 1-component stations have Z copied to N and E, which is outside its training
        domain, so treat those numbers as a weak hint. On real su traces the picker gets right it
        still says su ~75% of the time and eq ~17%.

        What we would like from you
          events.csv has one row per event. Please fill in marine_verdict
          (su / earthquake / explosion / other / pick wrong), corrected_pick for timing cases
          if the analyst pick is off, and any comment. traces.csv has the per-station numbers.

        Note: timing misses include sealed-test traces. Relabelling them changes the test set,
        so any change there will be reported separately from the original test result.
        ''')
    open(os.path.join(OUT, 'README.txt'), 'w').write(readme)
    shutil.make_archive(OUT, 'zip', os.path.dirname(OUT), os.path.basename(OUT))
    print(counts.to_string())
    print('done', flush=True)


if __name__ == '__main__':
    main()
