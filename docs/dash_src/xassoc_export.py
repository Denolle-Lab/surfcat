"""Dashboard section #xassoc (17 Oct): phase association on continuous data. Reads
data/assoc/{groups,esec,su,eq,coverage}.csv, data/assoc/out/*, data/assoc/eval/* (cont_pick.py,
assoc_truth.py, assoc_run.py, assoc_ours.py, assoc_eval.py) and writes xassoc_section.html for
build.py (__XASSOC__)."""
import json
import os
import sys

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
A = os.path.expanduser('~/surfcat/data/assoc')
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from assoc_eval import ts  # noqa: E402

S = pd.read_csv(f'{A}/eval/summary.csv')
M = pd.read_csv(f'{A}/eval/esec_matches.csv')
P = pd.read_csv(f'{A}/eval/esec_pickable.csv')
G = pd.read_csv(f'{A}/groups.csv')
G['split'] = ['dev' if int(g[1:]) % 2 == 0 else 'test' for g in G.group]
cov = pd.read_csv(f'{A}/coverage.csv')
su = pd.read_csv(f'{A}/su.csv')
eq = pd.read_csv(f'{A}/eq.csv')
AS = ['gamma', 'pyocto', 'real', 'phaselink', 'window', 'ransac']
ALAB = {'gamma': 'GaMMA', 'pyocto': 'PyOcto', 'real': 'REAL', 'phaselink': 'PhaseLink (trained here)', 'window': 'window + 3D locator (ours)', 'ransac': 'RANSAC (ours)'}
ACOL = {'gamma': '--v4', 'pyocto': '--gau', 'real': '--tri', 'phaselink': '--w01', 'window': '--fg', 'ransac': '--w03'}
RUNTIME = {'gamma': 1.3, 'pyocto': 0.6, 'real': 7.2, 'phaselink': 15, 'window': 3.8, 'ransac': 66}   # s per 24 h, 16 stations (g01, v4)
WES = pd.read_csv(f'{A}/eval/wes_check.csv')            # assoc_wes.py
WEV = pd.read_csv(f'{A}/eval/wes_events.csv')
WG3 = WES[(WES.assoc == 'gamma') & (WES.model == 'a3')].iloc[0]   # the most conservative setting, quoted apart
QE = pd.read_csv(f'{A}/qx/classes.csv').merge(G[['group', 'volc']], on='group')   # assoc_classify.py
QO = QE[QE.kind == 'other']
qn = lambda d, c: int((d.label == c).sum())
QROWS = ''.join(f'<tr><td>{lab}</td><td class="r num">{len(d)}</td>' + ''.join(f'<td class="r num">{qn(d, c)}</td>' for c in ('su', 'eq', 'px', 'no')) + '</tr>'
                for k, lab in [('other', 'uncatalogued ("other"), random sample'), ('su', 'matched to PNSN su (check)'), ('esec', 'matched to ESEC (check)'),
                               ('eq', 'matched to a ComCat earthquake by time (check)')] for d in [QE[QE.kind == k]])
WR = WES[~((WES.assoc == 'gamma') & (WES.model == 'a3'))]
BUDGET = 30

S['score'] = S.esec_recall + S.su_recall
dev = S[(S.split == 'dev') & (S.other_per_day <= BUDGET)]
SEL = dev.loc[dev.groupby(['assoc', 'model']).score.idxmax()][['assoc', 'model', 'cfg']]
T = SEL.merge(S[S.split == 'test'], on=['assoc', 'model', 'cfg'])


def agreement(sel):
    ev = {}
    for r in sel.itertuples():
        L = []
        for g in G.group:
            E = pd.read_csv(f'{A}/out/{r.assoc}/{r.model}/{r.cfg}/{g}.csv')
            if len(E):
                L.append(pd.DataFrame(dict(group=g, t=ts(E.time))))
        ev[r.assoc] = pd.concat(L)
    out = {}
    for a in ev:
        E, cnt = ev[a], np.zeros(len(ev[a]), int)
        for b in ev:
            if b == a:
                continue
            for g, h in E.groupby('group'):
                f = np.sort(ev[b][ev[b].group == g].t.values)
                if not len(f):
                    continue
                i = np.searchsorted(f, h.t.values)
                ok = np.zeros(len(h), bool)
                for d in (i - 1, i):
                    ok |= np.abs(f[np.clip(d, 0, len(f) - 1)] - h.t.values) <= 5
                cnt[E.group.values == g] += ok
        out[a] = (cnt >= 2).mean()
    return out


sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
import cont_pick as CP  # noqa: E402


def audit(sel):
    """Share within 5 km of the summit and median stations, by kind (other / su / esec), v4 settings."""
    es_ = pd.read_csv(f'{A}/esec.csv')
    es_['t'] = ts(es_.time)
    su_, eq_ = su.copy(), eq.copy()
    su_['t'] = ts(su_.time)
    eq_['tp'] = ts(eq_.t_p)
    out = {}
    for r in sel.itertuples():
        R = []
        for g in G.itertuples():
            E = pd.read_csv(f'{A}/out/{r.assoc}/{r.model}/{r.cfg}/{g.group}.csv')
            if not len(E):
                continue
            E['t'] = ts(E.time)
            k = np.full(len(E), 'other', dtype=object)
            for q in eq_[eq_.group == g.group].itertuples():
                k[(E.t >= q.tp - 15) & (E.t <= q.tp + (900 if q.mag >= 5.5 and q.dist_km > 1000 else 60))] = 'eq'
            for q in su_[su_.group == g.group].itertuples():
                k[(E.t >= q.t - 25) & (E.t <= q.t + 5)] = 'su'
            for q in es_[es_.group == g.group].itertuples():
                k[(E.t >= q.t - 60) & (E.t <= q.t + 150)] = 'esec'
            vla, vlo = CP.VOLC.get(g.volc, (E.lat.mean(), E.lon.mean()))
            E['d'] = np.hypot((E.lat - vla) * 110.57, (E.lon - vlo) * 111.32 * np.cos(np.radians(vla)))
            E['k'] = k
            R.append(E)
        R = pd.concat(R)
        out[r.assoc] = {kk: ((R[R.k == kk].d <= 5).mean(), R[R.k == kk].n_picks.median()) for kk in ('other', 'su', 'esec')}
    return out


AUD = audit(SEL[SEL.model == 'a4'])
rng = lambda kk, i=0, keys=('gamma', 'real', 'phaselink', 'window', 'ransac'): f'{min(AUD[a][kk][i] for a in keys):.0%}–{max(AUD[a][kk][i] for a in keys):.0%}'
rows, cls_rows = '', ''
CLS = ['falls', 'rock/ice avalanches', 'snow avalanches', 'debris flows / floods']
agree = {m: agreement(SEL[SEL.model == m]) for m in ('a4', 'a3')}
best = {}
for m in ('a4', 'a3'):
    for a in AS:
        q = T[(T.assoc == a) & (T.model == m)]
        if q.empty:
            continue
        r = q.iloc[0]
        mm = M[(M.assoc == a) & (M.model == m) & (M.cfg == r.cfg)].merge(P[P.model == m][['eventid', 'n_sta']], on='eventid')
        pk = mm[mm.n_sta >= 4]
        best[(a, m)] = dict(r=r, all=mm.found.mean(), pk=pk.found.mean(), n=len(mm), npk=len(pk),
                            cls={c: mm[mm.cls == c].found.mean() for c in CLS})
        rows += (f'<tr><td><span class="xl-sw" style="background:var({ACOL[a]})"></span>{ALAB[a]}</td><td>{"v4" if m == "a4" else "v3"}</td><td class="num tiny">{r.cfg}</td>'
                 f'<td class="r num">{r.events_per_day:.0f}</td><td class="r num">{r.other_per_day:.0f}</td><td class="r num">{r.eq_per_day:.1f}</td>'
                 f'<td class="r num">{r.su_recall:.2f}</td><td class="r num">{r.su4_recall:.2f}</td>'
                 f'<td class="r num">{mm.found.mean():.2f}</td><td class="r num">{pk.found.mean():.2f}</td>'
                 f'<td class="r num">{r.err_own_med:.1f}</td><td class="r num">{r.err_reloc_med:.1f}</td><td class="r num">{agree[m][a]:.0%}</td>'
                 f'<td class="r num">{RUNTIME[a]:g}</td></tr>')
    rows += '<tr><td colspan="14" style="border-bottom:2px solid var(--line);padding:0"></td></tr>'
for a in AS:
    b = best[(a, 'a4')]
    cls_rows += f'<tr><td><span class="xl-sw" style="background:var({ACOL[a]})"></span>{ALAB[a]}</td>' + ''.join(f'<td class="r num">{b["cls"][c]:.2f}</td>' for c in CLS) + f'<td class="r num">{b["all"]:.2f}</td></tr>'
pick_ceiling = {m: (P[P.model == m].n_sta >= 4).mean() for m in ('a4', 'a3')}
pick_cls = P[P.model == 'a4'].groupby('cls').n_sta.apply(lambda x: (x >= 4).mean())
cls_rows += '<tr class="best"><td>picked at ≥ 4 stations (ceiling)</td>' + ''.join(f'<td class="r num">{pick_cls[c]:.2f}</td>' for c in CLS) + f'<td class="r num">{pick_ceiling["a4"]:.2f}</td></tr>'

# chart data: every config, both splits
D = [dict(a=r.assoc, m=r.model, c=r.cfg, s=r.split, o=round(r.other_per_day, 1), e=round(r.esec_recall, 3), u=round(r.su_recall, 3),
          sel=bool(((SEL.assoc == r.assoc) & (SEL.model == r.model) & (SEL.cfg == r.cfg)).any())) for r in S.itertuples()]

days = G.hours.sum() / 24
nsta_h = (cov.z_hours.sum())
b4 = {a: best[(a, 'a4')] for a in AS}
top_e = max(AS, key=lambda a: b4[a]['all'])
lo_o = min(AS, key=lambda a: b4[a]['r'].other_per_day)

html = f'''<!-- ===================== 17 OCT: ASSOCIATION ON CONTINUOUS DATA ===================== -->
<section id="xassoc">
  <div class="head"><div class="eyebrow">27 · 17 Oct · PhaseLink, Wes check and QuakeXNet 21–22 Oct</div><h2>On continuous data the six associators end up within a few events of each other; all of them lose about a quarter of the events v4 does pick, because those picks do not line up</h2>
  <p class="muted">To run v4 / v3 on continuous data, picks from many stations must be grouped into events without knowing the events first. v4 and v3 (3-seed mean, thresholds 0.25 / 0.063, v4 with the E veto) were run over 24 h around every ESEC event with data ({len(G)} windows, overlapping ones merged; {days:.0f} days, {cov.shape[0]} station-windows, {nsta_h / 24:.0f} station-days of Z data from PNWstore / EarthScope). Six associators group the P picks: <b>GaMMA</b> (Gaussian mixture), <b>PyOcto</b> (space-time partitioning), <b>REAL</b> (grid search counting picks), <b>PhaseLink</b> (Ross et al. 2019: a recurrent network scores whether each of the next picks within 60 s belongs to a pick's event; trained here on 300,000 synthetic sequences built on these networks' station geometries with surface sources near the summit, 1.5–3.5 km/s, 0.3–1.2 s pick error and 1–15 noise picks per station-hour; linked picks are clustered and located with the section 19 locator), and two of ours: <b>window</b> (every pick opens a 17 s window, located with the section 19 locator) and <b>RANSAC</b> (random 4-station subsets, most stations within tolerance wins). All P-only with a homogeneous velocity. Each was run for 16 settings (velocity 1.5–3 km/s × pick tolerance 1 / 2 s × at least 4 / 5 stations; ours 2–4; PhaseLink 6: link threshold 0.5 / 0.7 / 0.9 × at least 4 / 5 stations). GENIE was not tried.</p>
  <p class="muted"><b>Scoring.</b> Truth: ESEC events (associated origin within −60…+150 s of the ESEC start), PNSN su events with picks at these stations ({len(su)} events, origin within −25…+5 s of the first su pick), and ComCat earthquakes ({len(eq)}, near the predicted arrival). Everything else is "other": a false event or an su event the catalogs miss. The settings were chosen on the even windows (dev) as the best ESEC + su recall with at most {BUDGET} other events per day, and are reported on the odd windows (test).</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{pick_ceiling["a4"]:.0%}</div><div class="l">ESEC events where v4 picks at least 4 stations within −60…+150 s: the most any associator can find. Debris flows / floods: {pick_cls[FL] if (FL := "debris flows / floods") else 0:.0%}.</div></div>
    <div class="key"><div class="v num">{min(b["all"] for b in b4.values()):.2f}–{max(b["all"] for b in b4.values()):.2f}</div><div class="l">ESEC recall of the six associators with v4 (all {b4[top_e]["n"]} ESEC events with data, dev and test windows). Of the events v4 did pick at ≥ 4 stations: {min(b["pk"] for b in b4.values()):.2f}–{max(b["pk"] for b in b4.values()):.2f}.</div></div>
    <div class="key"><div class="v num">{min(b["r"].other_per_day for b in b4.values()):.0f}–{max(b["r"].other_per_day for b in b4.values()):.0f}<small>/ day</small></div><div class="l">Associated events in no catalog (v4, test). Most sit within 5 km of a summit, like the catalogued su events, and look like real uncatalogued surface events (below).</div></div>
    <div class="key"><div class="v num">{b4["gamma"]["r"].err_own_med:.1f} / {b4["pyocto"]["r"].err_own_med:.1f}<small>km</small></div><div class="l">Median ESEC location error from GaMMA's / PyOcto's own locator. Relocated with the section 19 locator from the picks they associated, all six land at {min(b["r"].err_reloc_med for b in b4.values()):.1f}–{max(b["r"].err_reloc_med for b in b4.values()):.1f} km.</div></div>
  </div>

  <div class="card"><div class="btns" role="group" aria-label="Recall" id="xa2-k"><button class="b" data-k="e" aria-pressed="true">ESEC recall</button><button class="b" data-k="u" aria-pressed="false">PNSN su recall</button>
    <span class="muted small" style="margin-left:8px">split</span><button class="b" data-s="test" aria-pressed="true">test</button><button class="b" data-s="dev" aria-pressed="false">dev</button>
    <span class="muted small" style="margin-left:8px">model</span><button class="b" data-m="a4" aria-pressed="true">v4</button><button class="b" data-m="a3" aria-pressed="false">v3</button></div>
    <svg class="chart" id="c-xa2" viewBox="0 0 960 340" role="img" aria-label="Recall against uncatalogued events per day for every associator setting" style="margin-top:8px"></svg>
    <div class="legend" id="xa2-leg" style="margin-top:6px"></div>
    <p class="muted tiny">One dot per setting; ringed = the setting chosen on dev. Up and left is better: more catalogued events found for fewer uncatalogued ones. Hover for the setting.</p></div>

  <div class="card tw"><h3 style="margin-bottom:8px">Test windows, at the setting chosen on dev</h3>
    <table><thead><tr><th>Associator</th><th>Picks</th><th>Setting</th><th class="r">Events / day</th><th class="r">Other / day</th><th class="r">Eq / day</th><th class="r">su recall</th><th class="r">su ≥ 4 sta</th><th class="r">ESEC recall</th><th class="r">ESEC, of picked ≥ 4</th><th class="r">ESEC km (own)</th><th class="r">ESEC km (relocated)</th><th class="r">Found by ≥ 2 others</th><th class="r">s per day</th></tr></thead><tbody>{rows}</tbody></table>
    <p class="muted tiny" style="margin-top:8px">Setting: v = velocity (km/s), t = pick tolerance (s), n = minimum stations. ESEC recall here pools dev and test windows ({b4[top_e]["n"]} events) because each split has only 31; su recall and rates are test only ({int(T.su_n.iloc[0])} su events, {T.days.iloc[0]:.0f} days). "Found by ≥ 2 others": share of an associator's events that at least two other associators also report within 5 s. Runtime: one 24 h window, 16 stations, one CPU core (GaMMA, PyOcto, REAL multi-threaded off).</p></div>

  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">ESEC recall by class (v4)</h3>
      <table><thead><tr><th></th>{"".join(f'<th class="r">{c}</th>' for c in CLS)}<th class="r">all</th></tr></thead><tbody>{cls_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">The last row is the ceiling: share of ESEC events where v4 picked ≥ 4 stations in −60…+150 s.</p></div>
    <div class="card"><h3 style="margin-bottom:8px">What the "other" events are</h3>
      <p class="muted small">With v4 at the chosen settings, {rng("other")} of the uncatalogued events of GaMMA, REAL, PhaseLink and ours are located within 5 km of a summit, against {rng("su")} of matched PNSN su events and {rng("esec")} of ESEC events, with a similar median of {min(AUD[a]["other"][1] for a in AUD):.0f}–{max(AUD[a]["other"][1] for a in AUD):.0f} stations. {min(agree["a4"][a] for a in ("gamma", "real", "phaselink", "window", "ransac")):.0%}–{max(agree["a4"][a] for a in ("gamma", "real", "phaselink", "window", "ransac")):.0%} of all their events are also found by at least two other associators. So they are mostly coherent arrivals across the network: real surface events (the PNSN su catalog is far from complete) or small local earthquakes missing from ComCat. A true false-event rate needs a look at a sample of them; PyOcto's are the least consistent ({AUD["pyocto"]["other"][0]:.0%} near a summit, {agree["a4"]["pyocto"]:.0%} confirmed by others).</p>
      <p class="muted small" style="margin-top:8px"><b>Against Wes Thelen's catalog.</b> His list of surface events picked by eye (UTC, Rainier / St Helens / Hood) has {len(WEV)} events in these windows: {int((WEV.catalog == 'esec').sum())} are ESEC events, {int((WEV.catalog == 'su').sum())} a PNSN su event and {int((WEV.catalog == 'none').sum())} are in no catalog. The associators find {int(WR.wes_found.min())}–{int(WR.wes_found.max())} of the {len(WEV)} (v4 and v3, chosen settings, dev and test windows) and {int(WR.uncat_found.min())}–{int(WR.uncat_found.max())} of the {int((WEV.catalog == 'none').sum())} uncatalogued ones (GaMMA with v3, which makes about 5 events a day: {WG3.wes_found} and {WG3.uncat_found}), so at least part of the "other" events are real events the catalogs miss. Wes lists only the larger events: just {int(WR.other_wes.min())}–{int(WR.other_wes.max())} of each associator's {int(WR.other.min()):,}–{int(WR.other.max()):,} "other" events match one of his, which bounds the real share from below but does not measure precision.</p>
      <div class="tw" style="margin-top:8px"><table><thead><tr><th>Associator</th><th>Picks</th><th class="r">Wes events found</th><th class="r">of them uncatalogued</th><th class="r">"other" matching Wes</th></tr></thead><tbody>{"".join(f'<tr><td><span class="xl-sw" style="background:var({ACOL[r.assoc]})"></span>{ALAB[r.assoc]}</td><td>{"v4" if r.model == "a4" else "v3"}</td><td class="r num">{r.wes_found} / {r.wes_n}</td><td class="r num">{r.uncat_found} / {r.uncat_n}</td><td class="r num">{r.other_wes} / {r.other:,}</td></tr>' for r in WES.sort_values(["model", "assoc"], ascending=[False, True]).itertuples())}</tbody></table></div>
      <p class="muted small" style="margin-top:12px"><b>QuakeXNet on a random sample.</b> Our event classifier (QuakeXNet v3: earthquake, explosion, noise, surface event) was run on every picked station of {len(QO)} randomly chosen "other" events of v4 + GaMMA (the pick ±60 s; a station's class needs a probability of 0.5, else noise; majority vote per event). {qn(QO, "su")} of {len(QO)} ({qn(QO, "su") / len(QO):.0%}) are surface events, {qn(QO, "eq")} earthquakes, {qn(QO, "px")} explosions and none is noise; a median {QO.agree.median():.0%} of an event's stations agree. On the check sets it calls {qn(QE[QE.kind == "su"], "su")} of {int((QE.kind == "su").sum())} PNSN su events and {qn(QE[QE.kind == "esec"], "su")} of {int((QE.kind == "esec").sum())} ESEC events surface events, so its su label holds on these stations; the events matched to ComCat earthquakes by time alone are a mixed set ({qn(QE[QE.kind == "eq"], "eq")} of {int((QE.kind == "eq").sum())} called earthquakes) and do not test its earthquake label. By volcano: Rainier {qn(QO[QO.volc == "rainier"], "su")} of {int((QO.volc == "rainier").sum())} surface events, St Helens {qn(QO[QO.volc == "sthelens"], "su")} of {int((QO.volc == "sthelens").sum())} ({qn(QO[QO.volc == "sthelens"], "eq")} earthquakes). So most "other" events are real surface events missing from the PNSN catalog, about a fifth look like small earthquakes, and none is an association of noise picks.</p>
      <div class="tw" style="margin-top:8px"><table><thead><tr><th>Events (v4 + GaMMA)</th><th class="r">Classified</th><th class="r">su</th><th class="r">eq</th><th class="r">px</th><th class="r">noise</th></tr></thead><tbody>{QROWS}</tbody></table></div></div>
  </div>

  <ul class="find">
    <li><span class="pill ok">answer</span><div><b>No associator is clearly best; GaMMA and REAL remain the practical choice.</b> <span class="muted">At the dev-chosen settings the six find {min(b["all"] for b in b4.values()):.0%}–{max(b["all"] for b in b4.values()):.0%} of ESEC events with v4 and {T[T.model == 'a4'].su_recall.min():.0%}–{T[T.model == 'a4'].su_recall.max():.0%} of PNSN su events on test, differences of 1–3 events. GaMMA and REAL are fast, need no training, and at least two other associators report {agree["a4"]["gamma"]:.0%} / {agree["a4"]["real"]:.0%} of their events. Our simple window associator matches them, and PhaseLink, trained only on synthetic picks, lands in the same range (ESEC {b4["phaselink"]["all"]:.2f}, su {T[(T.model == 'a4') & (T.assoc == 'phaselink')].su_recall.iloc[0]:.2f} on test, {b4["phaselink"]["r"].other_per_day:.0f} other events a day, {agree["a4"]["phaselink"]:.0%} confirmed by others), so the gain from a sophisticated associator is small at this network size (5–30 stations).</span></div></li>
    <li><span class="pill wip">finding</span><div><b>Both the picker and the association lose events.</b> <span class="muted">v4 picks ≥ 4 stations for {pick_ceiling["a4"]:.0%} of ESEC events (floods only {pick_cls["debris flows / floods"]:.0%}), so the picker alone costs {1 - pick_ceiling["a4"]:.0%}. Of the events it does pick, the associators keep {min(b["pk"] for b in b4.values()):.0%}–{max(b["pk"] for b in b4.values()):.0%}; the rest have picks that do not line up within 1–2 s at the assumed velocity (emergent onsets, section 26). Because every associator loses the same events, this is a property of the picks, not of one associator: better-timed picks, or an envelope-based association for emergent events, would help more than switching associator.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>PyOcto needs a better locator.</b> <span class="muted">Its own locations are {b4["pyocto"]["r"].err_own_med:.1f} km off (median) with the 0D model, against {b4["pyocto"]["r"].err_reloc_med:.1f} km when its picks are relocated. Relocating every associator's events with the 3D section 19 locator equalises them.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>v3 vs v4.</b> <span class="muted">v3 makes fewer events per day at a similar su recall; GaMMA with v3 is the most conservative (about 5 events per day, ESEC recall ~0.4). The choice of picker sets the event rate more than the associator does.</span></div></li>
    <li><span class="pill no">caveat</span><div><b>What is not measured yet.</b> <span class="muted">Precision: QuakeXNet finds a signal in every one of {len(QO)} random "other" events ({qn(QO, "su") / len(QO):.0%} surface events, {qn(QO, "eq") / len(QO):.0%} earthquakes) and Wes's catalog confirms {int(WR.other_wes.min())}–{int(WR.other_wes.max())} per associator; whether the earthquake-like fifth are small local earthquakes missing from ComCat or misclassified surface events is open. Many windows overlap the training years and volcanoes (only 2023+ and Mt Hood are held out). Thirty-one ESEC events per split: differences of 0.05 in recall are one or two events.</span></div></li>
    <li><span class="pill wip">next</span><div><b>Proposed:</b> <span class="muted">deploy v4 + GaMMA (or REAL) with v ≈ 1.5–2.5 km/s, ≥ 4–5 stations, relocate with the 3D locator (section 19: source on the DEM surface, 3D source-station distance, one apparent speed), apply the section 26 QC flag, and run QuakeXNet on each event to split surface events from small earthquakes.</span></div></li>
  </ul>
  <p class="muted tiny">Sources: <code>scripts/cont_pick.py</code> (continuous picking), <code>assoc_truth.py</code>, <code>assoc_run.py</code> (GaMMA, PyOcto 0.2, REAL), <code>assoc_ours.py</code>, <code>assoc_phaselink.py</code> (model and linking after github.com/interseismic/PhaseLink, MIT), <code>assoc_eval.py</code>, <code>assoc_wes.py</code> + <code>wes_catalog.py</code> (Wes's catalog, not in the repository), <code>assoc_classify.py</code> (QuakeXNet v3 via our SeisBench fork); outputs in <code>data/assoc/</code>; this section <code>docs/dash_src/xassoc_export.py</code>.</p>
</section>
<script>
const XASSOC={json.dumps(dict(D=D, LAB=ALAB, COL=ACOL), separators=(',', ':'))};
addEventListener('DOMContentLoaded',()=>{{
  const svg=document.getElementById('c-xa2');if(!svg)return;const NS='http://www.w3.org/2000/svg',mk=(t,a,p)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}};
  const st={{k:'e',s:'test',m:'a4'}},X=XASSOC;
  function draw(){{svg.innerHTML='';const W=960,H=340,m={{l:56,r:20,t:24,b:44}};const d=X.D.filter(r=>r.s===st.s&&r.m===st.m);
    const xm=Math.max(...X.D.filter(r=>r.m===st.m).map(r=>r.o))*1.05,xs=v=>m.l+(W-m.l-m.r)*v/xm,ys=v=>H-m.b-(H-m.t-m.b)*v;
    const xt=[];for(let v=0;v<=xm;v+=10)xt.push(v);
    axes(svg,W,H,m,xs,ys,xt,[0,.2,.4,.6,.8,1],'uncatalogued ("other") events per day',st.k==='e'?'ESEC recall':'PNSN su recall',(st.m==='a4'?'v4':'v3')+' picks · '+st.s+' windows',v=>v,v=>v.toFixed(1));
    Object.keys(X.LAB).forEach(a=>{{const q=d.filter(r=>r.a===a).sort((p,q)=>p.o-q.o);
      q.forEach(r=>{{const x=xs(r.o),y=ys(r[st.k]);mk('circle',{{cx:x,cy:y,r:r.sel?7:5,fill:`var(${{X.COL[a]}})`,'fill-opacity':.85,stroke:r.sel?'var(--fg)':'var(--surface)','stroke-width':r.sel?2.5:1.5}},svg);
        const h=mk('circle',{{cx:x,cy:y,r:10,fill:'transparent'}},svg);h.addEventListener('mousemove',e=>showTip(e,`<b>${{X.LAB[a]}}</b> · ${{r.c}}${{r.sel?' (chosen on dev)':''}}<br>ESEC recall ${{r.e.toFixed(2)}} · su recall ${{r.u.toFixed(2)}}<br>${{r.o}} other events / day`));h.addEventListener('mouseleave',hideTip)}})}});
  }}
  const grp=(sel,key)=>document.querySelectorAll(sel).forEach(b=>b.onclick=()=>{{st[key]=b.dataset[key];document.querySelectorAll(sel).forEach(c=>c.setAttribute('aria-pressed',c===b));draw()}});
  grp('#xa2-k [data-k]','k');grp('#xa2-k [data-s]','s');grp('#xa2-k [data-m]','m');
  document.getElementById('xa2-leg').innerHTML=Object.keys(X.LAB).map(a=>`<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(${{X.COL[a]}})"/></svg>${{X.LAB[a]}}</span>`).join('');
  draw();
}});
</script>
'''
open(f'{H}/xassoc_section.html', 'w').write(html)
print(f'xassoc_section.html {len(html) / 1e6:.2f} MB')
print(T[['assoc', 'model', 'cfg', 'other_per_day', 'su_recall', 'esec_recall']].to_string())
print({k: (round(v['all'], 2), round(v['pk'], 2)) for k, v in best.items()}, agree)
