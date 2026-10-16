"""Dashboard section #xmaxerr (16 Oct): v4 / v3 pick locations by event class, and what drives the
largest errors once debris flows / floods are left out. Reads data/esec_loc/class_maxerr/*.csv
(scripts/esec_class_maxerr.py) and data/esec_loc/diag/locations_all.csv; writes
xmaxerr_section.html for build.py (__XMAXERR__)."""
import base64
import io
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser('~/surfcat/data/esec_loc')
C = pd.read_csv(f'{D}/class_maxerr/classes.csv')
E = pd.read_csv(f'{D}/class_maxerr/events.csv')
S = pd.read_csv(f'{D}/class_maxerr/stations.csv')
LOO = pd.read_csv(f'{D}/class_maxerr/loo.csv')
R = pd.read_csv(f'{D}/class_maxerr/rules.csv')
LA = pd.read_csv(f'{D}/diag/locations_all.csv').pivot_table(index='eventid', columns='method', values='err_km')
ORDER = ['falls', 'rock/ice avalanches', 'snow avalanches', 'debris flows / floods']
FL = 'debris flows / floods'
MLAB = {'a4': 'v4', 'a3': 'v3'}
BEST = ' class="best"'
FLAGPILL = '<span class="pill wip">flag</span>'
FAR = 5.0
WF = f'{D}/class_maxerr/waveforms'   # scripts/esec_maxerr_waveforms.py


def jpg(fn, q=70):
    b = io.BytesIO()
    Image.open(fn).convert('RGB').save(b, 'JPEG', quality=q)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()



E['flag'] = E.v_on_floor | (E.loo_max_shift > FAR)
nf = E[E.cls != FL].copy()

# ---- 1. class table ----------------------------------------------------------------------------
crow = ''
for c in ORDER:
    for i, m in enumerate(['a4', 'a3']):
        r = C[(C.cls == c) & (C.method == m)].iloc[0]
        f = lambda v, d=1: '·' if pd.isna(v) else f'{v:.{d}f}'
        first = f'<td rowspan="2"><b>{c}</b><br><span class="muted tiny">{int(r.n_esec)} ESEC events, {int(r.n_data)} with data at ≥ 4 stations</span></td>' if i == 0 else ''
        crow += (f'<tr{BEST if c == FL else ""}>{first}<td><span class="xl-sw" style="background:var(--xm-{m})"></span>{MLAB[m]}</td>'
                 f'<td class="r num">{int(r.n_loc)} / {int(r.n_data)}</td><td class="r num">{f(r.med)}</td><td class="r num">{f(r.p75)}</td>'
                 f'<td class="r num">{f(r["max"])}</td><td class="r num">{"·" if pd.isna(r.w3) else f"{r.w3:.0%}"}</td></tr>')
cc = C.set_index(['cls', 'method'])
fl4, fl3 = cc.loc[(FL, 'a4')], cc.loc[(FL, 'a3')]
nf_stats = {m: nf[nf.method == m].err_km for m in ('a4', 'a3')}

# ---- 2. dot plot data --------------------------------------------------------------------------
DOT = [dict(id=int(r.eventid), m=r.method, c=r.cls, e=round(r.err_km, 2), n=r['name'], t=r['type'], ns=int(r.n_sta),
            v=r.v, f=bool(r.flag), fl=bool(r.v_on_floor), ls=None if pd.isna(r.loo_max_shift) else round(r.loo_max_shift, 1))
       for _, r in E.iterrows()]

# ---- 3. worst non-flood events -----------------------------------------------------------------
W = nf[nf.err_km > FAR].sort_values('err_km', ascending=False)
wrow, kinds, wfig = '', {}, ''
for r in W.itertuples():
    lo = LOO[(LOO.eventid == r.eventid) & (LOO.method == r.method)].dropna(subset=['err_km'])
    lb = lo.loc[lo.err_km.idxmin()] if len(lo) else None
    st = S[(S.eventid == r.eventid) & (S.method == r.method)].sort_values('dist_esec_km')
    chips = ' '.join(f'<span class="xm-res{" bad" if b.bad else ""}" title="{b.sta}: {b.res_esec:+.1f} s at ESEC, p {b.p:.2f}{"" if pd.isna(b.snr) else f", env SNR {b.snr:.0f}"}, {b.dist_esec_km:.1f} km">{b.sta} {b.res_esec:+.1f}</span>' for b in st.itertuples())
    loo_cell = '·' if lb is None else f'{lb.err_km:.1f}<br><span class="muted tiny">−{lb.sta}</span>'
    if lb is not None and lb.err_km <= 3:
        why, k = f'one station: without <b>{lb.sta}</b> {lb.err_km:.1f} km', 'one'
    elif pd.notna(r.err_without_bad) and r.err_without_bad <= 3:
        why, k = f'{r.n_bad} wrong-time picks: without them {r.err_without_bad:.1f} km', 'few'
    else:
        why, k = 'no small set of picks explains it: few stations / velocity on the 1.5 km/s floor', 'poor'
    kinds.setdefault(r.method, {}).setdefault(k, []).append(int(r.eventid))
    wrow += (f'<tr><td class="num">{r.eventid}</td><td><span class="xl-sw" style="background:var(--xm-{r.method})"></span>{MLAB[r.method]}</td>'
             f'<td>{r.name}<br><span class="muted tiny">{r.type}</span></td><td class="r num">{r.err_km:.1f}</td>'
             f'<td class="r num">{r.n_sta} / {r.n_sta_picked}</td><td class="r num">{r.v:.1f}</td><td>{chips}</td>'
             f'<td class="r num">{"·" if pd.isna(r.err_without_bad) else f"{r.err_without_bad:.1f}"}</td>'
             f'<td class="r num">{loo_cell}</td>'
             f'<td class="tiny">{why}</td><td>{FLAGPILL if r.flag else ""}</td>'
             f'<td><button class="xm-wb" data-k="{r.eventid}_{r.method}">show</button></td></tr>')
    wfig += (f'<figure class="xm-wf" id="xm-wf-{r.eventid}_{r.method}" hidden><img alt="ESEC {r.eventid} {MLAB[r.method]} record section" '
             f'src="{jpg(f"{WF}/esec{r.eventid}_{r.method}.png")}"></figure>')

# bad vs good picks (non-flood)
s = S.merge(E[['eventid', 'method', 'cls']], on=['eventid', 'method'])
s = s[s.cls != FL]
bg = s.groupby('bad').agg(n=('sta', 'size'), p=('p', 'median'), snr=('snr', 'median'), d=('dist_esec_km', 'median'))
early = float((s[s.bad].res_esec < 0).mean())
nbad_ev = s[s.bad].groupby(['eventid', 'method']).size()

# ---- 4. rules ----------------------------------------------------------------------------------
RN = R[R.cls != FL]
base = RN[RN.rule == 'baseline'].set_index(['eventid', 'method']).err_km
RULES = ['baseline', 'env SNR >= 2', 'env SNR >= 3', 'pick p >= 2x threshold', 'leave-one-out misfit drop',
         'influence drop (one station moves it > 5 km)', 'merge co-located stations', 'merge + influence drop', 'v >= 2.0 km/s']
RLAB = {'baseline': 'as run (section 19)', 'env SNR >= 2': 'drop stations with envelope peak/noise < 2', 'env SNR >= 3': 'drop stations with envelope peak/noise < 3',
        'pick p >= 2x threshold': 'keep picks with probability ≥ 2 × threshold', 'leave-one-out misfit drop': 'drop a station if that cuts the misfit by > 40%',
        'influence drop (one station moves it > 5 km)': 'drop a station if it alone moves the location > 5 km',
        'merge co-located stations': 'count co-located stations once (LON/LO2, NED/REM, …)', 'merge + influence drop': 'both of the above',
        'v >= 2.0 km/s': 'velocity floor 2.0 km/s (was 1.5)'}
rrow = ''
for rule in RULES:
    cells = ''
    for m in ('a4', 'a3'):
        q = RN[(RN.rule == rule) & (RN.method == m)]
        e = q.err_km.dropna()
        j = pd.concat([base.xs(m, level=1), q.set_index('eventid').err_km], axis=1, keys=['b', 'r']).dropna()
        cells += (f'<td class="r num">{len(e)}</td><td class="r num">{e.median():.1f}</td><td class="r num">{e.quantile(.9):.1f}</td><td class="r num">{e.max():.1f}</td>'
                  f'<td class="r num">{"·" if rule == "baseline" else f"{(j.r < j.b - 1).sum()} / {(j.r > j.b + 1).sum()}"}</td>')
    rrow += f'<tr{BEST if rule == "baseline" else ""}><td>{RLAB[rule]}</td>{cells}</tr>'

# ---- 5. QC flag + fallback --------------------------------------------------------------------
qc = {}
for m in ('a4', 'a3'):
    q = nf[nf.method == m].set_index('eventid')
    far = q[q.err_km > FAR]
    hyb = q.err_km.copy()
    fb = LA.reindex(q.index[q.flag]).enveloc
    hyb[q.flag] = fb.fillna(q.err_km[q.flag])
    qc[m] = dict(n=len(q), nflag=int(q.flag.sum()), nfar=len(far), far_flag=int(far.flag.sum()),
                 unflag_max=q[~q.flag].err_km.max(), unflag_med=q[~q.flag].err_km.median(), flag_med=q[q.flag].err_km.median(),
                 floor=int(q.v_on_floor.sum()), hyb_med=hyb.median(), hyb_p90=hyb.quantile(.9), hyb_max=hyb.max(), hyb_far=int((hyb > FAR).sum()),
                 base_p90=q.err_km.quantile(.9), base_max=q.err_km.max(), nofb=int(fb.isna().sum()))

q4, q3 = qc['a4'], qc['a3']
worst4 = nf[nf.method == 'a4'].sort_values('err_km').iloc[-1]
worst3 = nf[nf.method == 'a3'].sort_values('err_km').iloc[-1]
k4 = kinds.get('a4', {})
k3 = kinds.get('a3', {})
fmt_ids = lambda L_: ', '.join(str(i) for i in L_) if L_ else 'none'

html = f'''<!-- ===================== 16 OCT: v4 / v3 BY CLASS, MAX ERROR ===================== -->
<style>
#xmaxerr{{--xm-a4:var(--v4);--xm-a3:var(--m-late)}}
.xm-res{{display:inline-block;font:500 .72rem var(--f-mono);padding:1px 5px;margin:1px 0;border-radius:4px;background:var(--sunk);white-space:nowrap}}
.xm-res.bad{{background:var(--bad-soft);color:var(--bad)}}
#xm-w td{{vertical-align:top}}
.xm-wbar{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}}
.xm-wb{{font:500 .75rem var(--f-mono);padding:3px 8px;border-radius:6px;border:1px solid var(--line);background:var(--sunk);color:var(--fg);cursor:pointer}}
.xm-wb.on{{background:var(--v4);color:#fff;border-color:var(--v4)}}
.xm-wf{{margin:0}}.xm-wf img{{width:100%;height:auto;display:block;background:#fff;border-radius:6px}}
</style>
<section id="xmaxerr">
  <div class="head"><div class="eyebrow">26 · Latest · 16 Oct</div><h2>v4 and v3 locate falls and rock/ice avalanches to about 2 km; the large errors come from a few mistimed picks or too few stations, not from noisy stations</h2>
  <p class="muted">Pick locations from section 19 (3D, association, residual cutoff 3 s), split by ESEC class: falls (rock / ice / debris falls), rock/ice avalanches (rock, ice and debris avalanches and slides), snow avalanches, and debris flows / floods (lahars, debris flows, outburst floods). Then, without floods, every event located more than {FAR:.0f} km from ESEC is opened up station by station. A pick is called <b>mistimed</b> when its residual is more than 1.5 s if the source were at the ESEC point (best velocity and origin time fitted there). Finally eight rules that need no reference location (so they could run on new events) are applied to every non-flood event.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{int(fl4.n_loc)} / {int(fl4.n_data)}</div><div class="l">Debris flows / floods with waveforms that v4 can locate at all ({int(fl3.n_loc)} for v3), and those land {fl4['med']:.0f} km (median) from ESEC. Floods fail at picking already: no clear first arrival.</div></div>
    <div class="key"><div class="v num">{cc.loc[("falls", "a4")]["med"]:.1f} · {cc.loc[("rock/ice avalanches", "a4")]["med"]:.1f} · {cc.loc[("snow avalanches", "a4")]["med"]:.1f}<small>km</small></div><div class="l">v4 median error for falls · rock/ice avalanches · snow avalanches. Rock/ice avalanches never exceed {cc.loc[("rock/ice avalanches", "a4")]["max"]:.1f} km; snow avalanches hold most of the tail.</div></div>
    <div class="key"><div class="v num">{worst4.err_km:.1f} / {worst3.err_km:.1f}<small>km</small></div><div class="l">Largest non-flood error, v4 (ESEC {int(worst4.eventid)}, {worst4['type']}) / v3 (ESEC {int(worst3.eventid)}, {worst3['type']}).</div></div>
    <div class="key"><div class="v num">{q4["far_flag"]} / {q4["nfar"]}</div><div class="l">v4 errors > {FAR:.0f} km caught by a reference-free flag (velocity on its 1.5 km/s floor, or one station moving the location > {FAR:.0f} km). Unflagged v4 events: max {q4["unflag_max"]:.1f} km.</div></div>
  </div>

  <div class="card tw"><h3 style="margin-bottom:8px">Location error by event class</h3>
    <table><thead><tr><th>Class</th><th>Model</th><th class="r">Located / with data</th><th class="r">Median km</th><th class="r">75th pct</th><th class="r">Max km</th><th class="r">≤ 3 km</th></tr></thead><tbody>{crow}</tbody></table>
    <p class="muted tiny" style="margin-top:8px">"With data" = waveforms (Z) returned at 4 or more stations within 40 km. Not located = fewer than 4 stations picked, or fewer than 4 consistent picks after the 3 s residual cut. ESEC subtypes as listed in the catalog; snow avalanches are a separate ESEC class from rock/ice avalanches.</p></div>

  <div class="card"><svg class="chart" id="c-xm" viewBox="0 0 960 330" role="img" aria-label="Location error of every event, by class and model"></svg>
    <div class="legend" style="margin-top:6px"><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(--xm-a4)"/></svg>v4</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(--xm-a3)"/></svg>v3</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="none" stroke="var(--fg)" stroke-width="2"/></svg>ring = flagged (velocity on floor or one station moves it &gt; {FAR:.0f} km)</span></div>
    <p class="muted tiny">One dot per event and model; log scale. Hover for the event. Dashed line: {FAR:.0f} km.</p></div>

  <div class="card tw"><h3 style="margin-bottom:8px">Every non-flood error above {FAR:.0f} km, station by station</h3>
    <table id="xm-w"><thead><tr><th>ESEC</th><th>Model</th><th>Event</th><th class="r">km</th><th class="r">Stations used / picked</th><th class="r">v km/s</th><th>Residual at the ESEC point, s (nearest station first; red = mistimed &gt; 1.5 s)</th><th class="r">km without mistimed picks</th><th class="r">best km leaving one station out</th><th>Why</th><th>QC</th><th>Waveforms</th></tr></thead><tbody>{wrow}</tbody></table>
    <p class="muted tiny" style="margin-top:8px">"km without mistimed picks" uses the ESEC location to decide which picks are wrong, so it is a diagnosis, not something one could do on a new event. Hover a residual for pick probability, envelope SNR and distance.</p></div>

  <div class="card" id="xm-wfcard"><h3 style="margin-bottom:4px">Waveforms of these events</h3>
    <p class="muted tiny" style="margin-bottom:8px">Pick a row (or "show" in the table). Vertical traces, 1–20 Hz, each scaled to its own max, purple = envelope; ordered by 3D distance from the ESEC point. Black = stations used in the location, grey = other stations with data out to 5 km beyond the farthest used one. Thick orange = the model's pick used (red = mistimed, &gt; 1.5 s at ESEC), dotted orange = a pick not used. Blue dashed = predicted P if the source were at the ESEC point (best velocity and origin time fitted there, as for the residuals); green dotted = predicted P from the model's own location and velocity. Right-hand label: station, km to ESEC, residual at ESEC.</p>
    <div class="xm-wbar">{''.join(f'<button class="xm-wb" data-k="{r.eventid}_{r.method}">{r.eventid} · {MLAB[r.method]} · {r.err_km:.0f} km</button>' for r in W.itertuples())}</div>
    {wfig}</div>

  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">Mistimed vs consistent picks (non-flood)</h3>
      <table><thead><tr><th></th><th class="r">Picks</th><th class="r">Median p</th><th class="r">Median env SNR</th><th class="r">Median km to ESEC</th></tr></thead><tbody>
      <tr><td>consistent (≤ 1.5 s)</td><td class="r num">{int(bg.loc[False, "n"])}</td><td class="r num">{bg.loc[False, "p"]:.2f}</td><td class="r num">{bg.loc[False, "snr"]:.0f}</td><td class="r num">{bg.loc[False, "d"]:.1f}</td></tr>
      <tr><td>mistimed (&gt; 1.5 s)</td><td class="r num">{int(bg.loc[True, "n"])}</td><td class="r num">{bg.loc[True, "p"]:.2f}</td><td class="r num">{bg.loc[True, "snr"]:.0f}</td><td class="r num">{bg.loc[True, "d"]:.1f}</td></tr></tbody></table>
      <p class="muted tiny" style="margin-top:8px">{early:.0%} of mistimed picks are early, {1 - early:.0%} late. Envelope SNR = envelope peak over pre-event noise at that station (section 23). Mistimed picks sit on stations that clearly record the event.</p></div>
    <div class="card tw"><h3 style="margin-bottom:8px">Flag, then fall back to env-loc</h3>
      <table><thead><tr><th></th><th class="r">v4</th><th class="r">v3</th></tr></thead><tbody>
      <tr><td>events flagged</td><td class="r num">{q4["nflag"]} / {q4["n"]}</td><td class="r num">{q3["nflag"]} / {q3["n"]}</td></tr>
      <tr><td>errors &gt; {FAR:.0f} km that are flagged</td><td class="r num">{q4["far_flag"]} / {q4["nfar"]}</td><td class="r num">{q3["far_flag"]} / {q3["nfar"]}</td></tr>
      <tr><td>median km, unflagged / flagged</td><td class="r num">{q4["unflag_med"]:.1f} / {q4["flag_med"]:.1f}</td><td class="r num">{q3["unflag_med"]:.1f} / {q3["flag_med"]:.1f}</td></tr>
      <tr><td>max km, unflagged</td><td class="r num">{q4["unflag_max"]:.1f}</td><td class="r num">{q3["unflag_max"]:.1f}</td></tr>
      <tr><td>picks only: 90th pct / max km</td><td class="r num">{q4["base_p90"]:.1f} / {q4["base_max"]:.1f}</td><td class="r num">{q3["base_p90"]:.1f} / {q3["base_max"]:.1f}</td></tr>
      <tr><td>env-loc when flagged: 90th pct / max km</td><td class="r num">{q4["hyb_p90"]:.1f} / {q4["hyb_max"]:.1f}</td><td class="r num">{q3["hyb_p90"]:.1f} / {q3["hyb_max"]:.1f}</td></tr>
      <tr><td>errors &gt; {FAR:.0f} km after fallback</td><td class="r num">{q4["hyb_far"]} (was {q4["nfar"]})</td><td class="r num">{q3["hyb_far"]} (was {q3["nfar"]})</td></tr></tbody></table>
      <p class="muted tiny" style="margin-top:8px">Flagged events without an env-loc location keep the pick location (v4 {q4["nofb"]}, v3 {q3["nofb"]}).</p></div>
  </div>

  <div class="card tw"><h3 style="margin-bottom:8px">Reference-free rules, every non-flood event</h3>
    <table><thead><tr><th rowspan="2">Rule</th><th colspan="5" class="r">v4</th><th colspan="5" class="r">v3</th></tr>
    <tr><th class="r">n</th><th class="r">median</th><th class="r">p90</th><th class="r">max</th><th class="r">better / worse</th><th class="r">n</th><th class="r">median</th><th class="r">p90</th><th class="r">max</th><th class="r">better / worse</th></tr></thead><tbody>{rrow}</tbody></table>
    <p class="muted tiny" style="margin-top:8px">km from ESEC. "better / worse" = events whose error drops / rises by more than 1 km against the rule-free run. Judged on the same events the rules are meant for, so any gain is an upper bound.</p></div>

  <ul class="find">
    <li><span class="pill ok">answer</span><div><b>Floods are worse, and mostly at the picking stage.</b> <span class="muted">Of {int(fl4.n_data)} debris flows / floods with data, v4 and v3 locate only {int(fl4.n_loc)} each, at {fl4['med']:.0f} and {fl3['med']:.0f} km median. The onset is a slow rise over tens of seconds with no first arrival, so the picker either stays silent or picks noise. Floods need an envelope or amplitude locator, not picks.</span></div></li>
    <li><span class="pill ok">answer</span><div><b>Without floods, v4 is good on falls and rock/ice avalanches.</b> <span class="muted">Median {cc.loc[("falls", "a4")]["med"]:.1f} and {cc.loc[("rock/ice avalanches", "a4")]["med"]:.1f} km, and every rock/ice avalanche within {cc.loc[("rock/ice avalanches", "a4")]["max"]:.1f} km. Snow avalanches (median {cc.loc[("snow avalanches", "a4")]["med"]:.1f} km, 75th pct {cc.loc[("snow avalanches", "a4")]["p75"]:.1f}) and one ice fall (ESEC 128) make the tail. v3 is similar: smaller maximum ({worst3.err_km:.1f} vs {worst4.err_km:.1f} km), same tail events.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>Noisy stations are not the cause.</b> <span class="muted">Mistimed picks are on stations with envelope SNR around {bg.loc[True, "snr"]:.0f} (consistent picks: {bg.loc[False, "snr"]:.0f}); an SNR gate at 2 or 3 removes nothing. The picks are on the event, just at the wrong moment: on emergent avalanche onsets the model fires on a precursor or on a later pulse ({early:.0%} early / {1 - early:.0%} late). Their pick probability is lower (median {bg.loc[True, "p"]:.2f} vs {bg.loc[False, "p"]:.2f}), but not cleanly separable.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>Three kinds of large error.</b> <span class="muted">(1) One station: removing it alone fixes the location (v4 {fmt_ids(k4.get("one"))}; v3 {fmt_ids(k3.get("one"))}), e.g. ESEC 179, where KAUT picks 14 s early and the locator absorbs it by moving the source 15 km with the slowest velocity. (2) A few mistimed picks: removing the 1–4 inconsistent ones gives ≤ 3 km (v4 {fmt_ids(k4.get("few"))}; v3 {fmt_ids(k3.get("few"))}); in ESEC 176 (v3) and 128 the co-located LON and LO2 carry the same wrong pick twice. (3) Poorly constrained: 4–6 stations, velocity on its 1.5 km/s floor, no small subset explains it (v4 {fmt_ids(k4.get("poor"))}; v3 {fmt_ids(k3.get("poor"))}).</span></div></li>
    <li><span class="pill no">no gain</span><div><b>No single reference-free rule fixes the tail.</b> <span class="muted">Each rule rescues a few events and breaks others; with 4–6 stations, dropping one also removes needed geometry. The probability gate (2 × threshold) gives the best v4 median (1.2 km) but locates only 24 of 38 events.</span></div></li>
    <li><span class="pill ok">use</span><div><b>Detect instead of fix.</b> <span class="muted">"Velocity on the floor, or one station moves the location > {FAR:.0f} km" flags {q4["far_flag"]} of {q4["nfar"]} v4 errors above {FAR:.0f} km while unflagged events stay within {q4["unflag_max"]:.1f} km. Falling back to env-loc for flagged events cuts v4 errors > {FAR:.0f} km from {q4["nfar"]} to {q4["hyb_far"]} (v3 {q3["nfar"]} → {q3["hyb_far"]}). Report flagged events with a larger uncertainty, or locate them with envelopes / amplitudes.</span></div></li>
    <li><span class="pill wip">next</span><div><b>To improve the picks themselves:</b> <span class="muted">count co-located stations once; re-pick each station in a window predicted from a first location (section 21 idea) so a precursor or a later pulse is not chosen; for snow avalanches try an onset definition on the envelope (first sustained rise) rather than the first P-like spike; test on held-out events, since the flag thresholds were chosen here.</span></div></li>
  </ul>
  <p class="muted tiny">Sources: <code>scripts/esec_class_maxerr.py</code> (reproduces the section 19 locations exactly, then diagnostics and rules) → <code>data/esec_loc/class_maxerr/{{classes,events,stations,loo,rules}}.csv</code>; this section <code>docs/dash_src/xmaxerr_export.py</code>.</p>
</section>
<script>
const XMAX={json.dumps(DOT, separators=(',', ':'))};
addEventListener('DOMContentLoaded',()=>{{
  const wsel=(k,go)=>{{document.querySelectorAll('.xm-wf').forEach(f=>f.hidden=f.id!=='xm-wf-'+k);
    document.querySelectorAll('#xm-wfcard .xm-wb').forEach(b=>b.classList.toggle('on',b.dataset.k===k));
    if(go)document.getElementById('xm-wfcard').scrollIntoView({{behavior:'smooth',block:'start'}})}};
  document.querySelectorAll('.xm-wb').forEach(b=>b.addEventListener('click',()=>wsel(b.dataset.k,!!b.closest('#xm-w'))));
  const fb=document.querySelector('#xm-wfcard .xm-wb');if(fb)wsel(fb.dataset.k,false);
}});
addEventListener('DOMContentLoaded',()=>{{
  const svg=document.getElementById('c-xm');if(!svg)return;const NS='http://www.w3.org/2000/svg',mk=(t,a,p)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}};
  const CL={json.dumps(ORDER)},W=960,Hh=330,m={{l:56,r:16,t:16,b:48}};
  const lo=Math.log10(.1),hi=Math.log10(40),ys=v=>Hh-m.b-(Hh-m.t-m.b)*(Math.log10(Math.max(v,.1))-lo)/(hi-lo);
  const bw=(W-m.l-m.r)/CL.length;
  [.1,.3,1,3,10,30].forEach(v=>{{mk('line',{{x1:m.l,x2:W-m.r,y1:ys(v),y2:ys(v),class:'grid'}},svg);mk('text',{{x:m.l-8,y:ys(v)+4,'text-anchor':'end'}},svg).textContent=v}});
  mk('line',{{x1:m.l,x2:W-m.r,y1:ys(5),y2:ys(5),stroke:'var(--muted)','stroke-dasharray':'4 3'}},svg);
  const yl=mk('text',{{x:14,y:(Hh-m.b+m.t)/2,transform:`rotate(-90 14 ${{(Hh-m.b+m.t)/2}})`,'text-anchor':'middle'}},svg);yl.textContent='km from ESEC (log)';
  CL.forEach((c,ci)=>{{const x0=m.l+bw*ci;mk('text',{{x:x0+bw/2,y:Hh-m.b+22,'text-anchor':'middle',class:'lbl'}},svg).textContent=c;
    ['a4','a3'].forEach((mm,k)=>{{const pts=XMAX.filter(d=>d.c===c&&d.m===mm).sort((a,b)=>a.e-b.e),cx=x0+bw*(k?.66:.34);
      mk('text',{{x:cx,y:Hh-m.b+38,'text-anchor':'middle'}},svg).textContent=(mm==='a4'?'v4':'v3')+' · '+pts.length;
      pts.forEach((d,i)=>{{const jx=cx+((i%5)-2)*7,y=ys(d.e);
        const c_=mk('circle',{{cx:jx,cy:y,r:5,fill:`var(--xm-${{mm}})`,stroke:d.f?'var(--fg)':'var(--surface)','stroke-width':d.f?2:1.5}},svg);
        const h=mk('circle',{{cx:jx,cy:y,r:9,fill:'transparent'}},svg);
        h.addEventListener('mousemove',ev=>showTip(ev,`<b>ESEC ${{d.id}}</b> · ${{mm==='a4'?'v4':'v3'}}<br>${{d.n}}<br>${{d.t}}<br>${{d.e.toFixed(1)}} km · ${{d.ns}} stations · v ${{d.v}} km/s${{d.f?`<br>flagged: ${{d.fl?'velocity on floor':''}}${{d.fl&&d.ls>5?', ':''}}${{d.ls>5?'one station moves it '+d.ls+' km':''}}`:''}}`));h.addEventListener('mouseleave',hideTip)}})}})}});
}});
</script>
'''
open(f'{H}/xmaxerr_section.html', 'w').write(html)
print(f'xmaxerr_section.html {len(html) / 1e6:.2f} MB', kinds, q4, q3)
