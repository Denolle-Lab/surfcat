"""Dashboard section #xnwac (20 Oct): the location methods tested on avalanches located by NWAC
observers. Reads data/nwac_loc/{summary,events,picks,locations}.csv, data/nwac_loc/wide/* and
data/esec_loc/combine/locations.csv (scripts/nwac_*.py, esec_combine.py) and writes
xnwac_section.html for build.py (__XNWAC__)."""
import base64
import html
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
N = os.path.expanduser('~/surfcat/data/nwac_loc')
R = os.path.expanduser('~/surfcat/data/reference/nwac')
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from nwac_eval import idtest  # noqa: E402

VOLC = {'rainier': 'Rainier', 'sthelens': 'St Helens', 'hood': 'Hood'}
TIMEFROM = {'USGS time': 'USGS seismic time (NWAC comment)', 'witnessed': 'witnessed / triggered',
            'Wes time': "Wes's catalog", 'Wes remark': "Wes's catalog, by side remark", 'archive time': 'archived report'}
METH = [('a4', 'v4'), ('a3', 'v3'), ('env_onset', 'env. onset'), ('enveloc', 'env-loc')]
FAR = 5.0


def jpg(fn, q=70):
    b = io.BytesIO()
    Image.open(fn).convert('RGB').save(b, 'JPEG', quality=q)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def km(v):
    return '—' if pd.isna(v) else f'{v:.1f}'


S = pd.read_csv(f'{N}/summary.csv')
r1 = pd.read_csv(f'{N}/candidates.csv')
r2 = pd.read_csv(f'{N}/wide/candidates.csv')
cand = pd.concat([r1.assign(local=r1.local_time.str[:10]), r2[r2.source != 'idtest']], ignore_index=True)
cand['day'] = cand.eventid.str.slice(4, 12)
S = S.merge(cand[['eventid', 'nwac_id', 'day']], on='eventid', how='left')
pk = pd.read_csv(f'{N}/picks.csv')
npk = pk[pk.best].groupby(['eventid', 'method']).sta.nunique().unstack()
loc = pd.read_csv(f'{N}/locations.csv')
loc = loc[loc.variant == '3d_assoc'].set_index(['eventid', 'method'])
av = pd.read_csv(f'{R}/avalanches.csv')
ar = pd.read_csv(f'{R}/archive.csv')
# ESEC on the same footing: per event, median of the same onset methods' own locations (no analyst
# picks, which NWAC events do not have); one method -> its own location (as nwac_eval.py)
ela = pd.read_csv(os.path.expanduser('~/surfcat/data/esec_loc/diag/locations_all.csv'))
eev = pd.read_csv(os.path.expanduser('~/surfcat/data/esec_loc/events.csv')).set_index('eventid')
rows_e = []
for e, g in ela[ela.method.isin(['a4', 'a3', 'env_onset', 'enveloc'])].groupby('eventid'):
    lat0, lon0 = eev.loc[e, 'latitude'], eev.loc[e, 'longitude']
    x = (g.lon - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (g.lat - lat0) * 110.57
    rows_e.append(dict(eventid=e, err_km=float(np.hypot(np.median(x), np.median(y)))))
es = pd.DataFrame(rows_e)

timed = S[S.match.str.startswith('timed')].copy()
scored = timed[~timed.ref_seismic]
found = scored[scored.found]
located = found[found.onset_median_km.notna()]
strict = located[located.match == 'timed']
date = S[S.match == 'date window']
it = idtest()
hit24 = int(it[it.window_rule == 'id test 24 h'].hit.sum())
hit72 = int(it[it.window_rule == 'id test 72 h'].hit.sum())
n24 = int((it.window_rule == 'id test 24 h').sum())


def when(r):
    d = r.day
    return f'{d[:4]}-{d[4:6]}-{d[6:]}'


def note(r):
    e = r.eventid
    p = {m: int(npk.loc[e, m]) if e in npk.index and pd.notna(npk.loc[e, m]) else 0 for m in ('a4', 'a3')}
    picks = f"picks v4 {p['a4']} / v3 {p['a3']} stations"
    if not r.found:
        return 'no signal in the window'
    if pd.isna(r.onset_median_km):
        if max(p.values()) < 4:
            return f'not located: {picks}'
        return f'not located: {picks}, no 4 consistent (residual &gt; 3 s)'
    out = [picks]
    for m in ('a4', 'a3'):
        if (e, m) in loc.index:
            q = loc.loc[(e, m)]
            if q.n_sta == 4 and q.misfit_s < 0.05:
                out.append(f'{"v4" if m == "a4" else "v3"}: 4 picks fit exactly (misfit {q.misfit_s:.2f} s)')
    if r.n_onset == 1 and pd.notna(r.enveloc_km) and pd.isna(r.a4_km) and pd.isna(r.a3_km):
        out.append('env-loc only')
    return '; '.join(out)


# per-event table: located (by error), found but not located, not found; the USGS-entered one last
order = pd.concat([located.sort_values('onset_median_km'), found[found.onset_median_km.isna()],
                   scored[~scored.found], timed[timed.ref_seismic]])
rows = []
for r in order.itertuples():
    pill = ''
    if r.ref_seismic:
        pill = ' <span class="pill no">not scored</span>'
    elif r.window_rule == 'Wes remark':
        pill = ' <span class="pill wip">remark</span>'
    sig = (f'{r.peak_snr:.1f} · {int(r.dur_s)} s' if r.found else '—')
    med = r.onset_median_km
    medc = '' if pd.isna(med) else (' style="color:var(--bad);font-weight:600"' if med > FAR else ' style="font-weight:600"')
    rows.append(f'<tr><td class="num">{when(r)}</td><td>{VOLC[r.volcano]}</td><td>{html.escape(str(r.name))}{pill}</td>'
                f'<td class="r">D{r.d_size:g}</td><td class="small">{TIMEFROM[r.window_rule]}</td><td class="r">{sig}</td>'
                + ''.join(f'<td class="r">{km(getattr(r, f"{m}_km"))}</td>' for m, _ in METH)
                + f'<td class="r"{medc}>{km(med)}</td><td class="small muted">{note(r)}</td></tr>')
TBL = '\n'.join(rows)

# identification test table
ev = pd.read_csv(f'{N}/events.csv').set_index('eventid')
irows = []
for r in it.sort_values(['eventid']).itertuples():
    base = r.eventid.rsplit('_idtest', 1)[0]
    e = ev.loc[base]
    w = '24 h (the avalanche day)' if r.window_rule.endswith('24 h') else '72 h (day and 2 days before)'
    res = '<span class="pill ok">yes</span>' if r.hit else '<span class="pill no">no</span>'
    off = '' if r.hit else f'{r.dt_s / 3600:+.1f} h'
    day = pd.Timestamp(e.start).tz_localize('UTC').tz_convert('America/Los_Angeles')
    irows.append(f'<tr><td>{VOLC[e.volcano]}, {html.escape(str(e["name"]))} D{e.d_size:g}, {day:%d %b %Y}</td><td>{w}</td>'
                 f'<td class="r">{int(r.n_ok)}</td><td>{res}</td><td class="r">{off}</td></tr>')
ITBL = '\n'.join(irows)

# chart data: onset-median errors, ESEC (section 19 events) and NWAC
CH = dict(esec=[[round(float(r.err_km), 2), f'ESEC {int(r.eventid)}'] for r in es.itertuples()],
          nwac=[[round(float(r.onset_median_km), 2), f'{when(r)} {VOLC[r.volcano]}, {r.name} D{r.d_size:g}',
                 1 if r.match == 'timed' else 0] for r in located.itertuples()])
e_med, n_med, s_med = es.err_km.median(), located.onset_median_km.median(), strict.onset_median_km.median()
e_far, n_far = int((es.err_km > FAR).sum()), int((located.onset_median_km > FAR).sum())
n_in3 = int((located.onset_median_km <= 3).sum())

IMG_ID = jpg(f'{N}/wide/idtest_examples.png')
IMG_F1 = jpg(f'{N}/figures/' + next(f for f in os.listdir(f'{N}/figures') if 'nwac20211223' in f))
IMG_F2 = jpg(f'{N}/figures/' + next(f for f in os.listdir(f'{N}/figures') if 'nwac20230309' in f))
n_api, n_arch = len(av), len(ar)
api_span = f"{av.date.min()[:7]} – {av.date.max()[:7]}"
arch_dates = pd.to_datetime(ar.date, errors='coerce')
arch_span = f"{arch_dates.min():%Y-%m} – {arch_dates.max():%Y-%m}"
n_cand, n_timed = len(S), len(scored)
date_found = int(date.found.sum())

out = f'''<!-- ===================== 20 OCT: INDEPENDENT CHECK WITH NWAC AVALANCHES ===================== -->
<style>
.xn-wf{{margin:0}}.xn-wf img{{width:100%;height:auto;display:block;background:#fff;border-radius:6px}}
.xn-wf figcaption{{font-size:.8rem;color:var(--muted);margin-top:6px}}
</style>
<section id="xnwac">
  <div class="head"><div class="eyebrow">28 · Latest · 20 Oct</div><h2>On avalanches located by NWAC observers, the onset locations land within 2 km in 5 of 8 cases; the misses come from too few or badly timed picks, and the largest Hood avalanches are not located at all</h2>
  <p class="muted">Sections 19–27 measure location error against ESEC, on the same 49 events the locator was tuned on, and part of them overlap the training data, so those numbers are optimistic. Here the reference is independent: the map pin a Northwest Avalanche Center (NWAC) observer put on an avalanche, for avalanches neither the picker nor the locator has seen. NWAC reports carry a pin and a size but rarely a time, so each avalanche first has to be found in the continuous data. That only works when the time is known from somewhere else: the USGS (in NWAC's comments), a witness or explosive trigger, Wes Thelen's surface-flow catalog, or the archived report itself. The location methods are those of section 19, run unchanged.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{len(located)}<small>of {len(found)}</small></div><div class="l">Timed avalanches located, of those whose signal was found ({n_timed} timed candidates with an independent pin at Rainier, St Helens and Hood).</div></div>
    <div class="key"><div class="v num">{n_med:.1f}<small>km</small></div><div class="l">Median error of the median of the onset locations (v4, v3, envelope onset, env-loc). ESEC with the same methods: {e_med:.1f} km ({len(es)} events). Without the two "remark" matches: {s_med:.1f} km ({len(strict)} events).</div></div>
    <div class="key"><div class="v num">{n_far}<small>of {len(located)}</small></div><div class="l">More than 5 km off. ESEC: {e_far} of {len(es)}. {n_in3} of {len(located)} are within 3 km.</div></div>
    <div class="key"><div class="v num">{hit24} / {n24} · {hit72} / {n24}</div><div class="l">Identification test: with only the date known, the largest signal in a 1-day / 3-day window is the avalanche this often. Date-only reports are therefore not used.</div></div>
  </div>

  <div class="card">
    <svg class="chart" id="c-xn" viewBox="0 0 960 230" role="img" aria-label="Location error of each event, ESEC and NWAC, on a log scale"></svg>
    <div class="legend" id="xn-leg"><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(--pn)"/></svg>ESEC (sections 19–27), same methods</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="var(--gau)"/></svg>NWAC, timed</span><span><svg width="14" height="14"><circle cx="7" cy="7" r="4.5" fill="var(--surface)" stroke="var(--gau)" stroke-width="2"/></svg>NWAC, Wes remark</span><span><svg width="14" height="14"><line x1="7" y1="1" x2="7" y2="13" stroke="var(--fg)" stroke-width="2"/></svg>median</span></div>
    <p class="muted small">One dot per event: distance from the reference to the median of the onset locations (v4, v3, envelope onset, env-loc; no analyst picks, so ESEC here differs slightly from section 19 and the esec_loc2 page). Hover for the event.</p>
  </div>

  <div class="card tw">
    <table>
      <thead><tr><th>Date</th><th>Volcano</th><th>NWAC place</th><th class="r">Size</th><th>Time from</th><th class="r">Peak SNR · above 2</th>{''.join(f'<th class="r">{lab} km</th>' for _, lab in METH)}<th class="r">Onset median km</th><th>Note</th></tr></thead>
      <tbody>
{TBL}
      </tbody>
    </table>
    <p class="muted small" style="margin-top:10px">Errors are distances from the NWAC pin. "remark": Wes's catalog has several events in the report's window and this one was chosen by his side-of-mountain note, which is itself a seismic guess, so these two are shown apart. "not scored": the NWAC record was entered by the USGS from seismic data alone, without a photo, so its pin is not an independent reference. Peak SNR is the detection statistic (third-largest station SNR); env. onset = envelope onsets located with the pick locator; env-loc = XCOR.</p>
  </div>

  <div class="card"><h3>Why date-only reports are left out</h3>
    <p class="muted small" style="margin:6px 0 12px">The {len(it) // 2} timed avalanches above that were found within minutes of their known time were searched again as if only the date were known: the avalanche day alone, and that day with the two days before (NWAC's usual "it ran in the last two days"). The largest detection is the avalanche in {hit24} of {n24} one-day and {hit72} of {n24} three-day windows. On storm days these volcanoes produce many surface events; on 27 Jan 2024 at St Helens the 3-day window holds 48 detections. Wes's catalog shows the same: four signals at St Helens on 6 Jan 2022, two of them large avalanches, and for an NWAC Clark Canyon avalanche (Hood, 28 Feb 2022) he notes no obvious seismic signal, while that day's signal belonged to a White River avalanche. So the {date_found} detections in date-only windows are not used to score locations.</p>
    <div class="cols"><div class="tw"><table><thead><tr><th>Avalanche</th><th>Window</th><th class="r">Detections</th><th>Largest = avalanche</th><th class="r">Chosen vs true</th></tr></thead><tbody>
{ITBL}
    </tbody></table></div>
    <figure class="xn-wf"><img src="{IMG_ID}" alt="Detection statistic over three 3-day windows with every detection, the largest one and the known avalanche time"><figcaption>Three of the 3-day windows. Red: the largest detection, which would be taken as the avalanche; green dashed: the known time. Only the long White River avalanche (bottom) stands out.</figcaption></figure></div>
  </div>

  <div class="card">
    <ul class="find">
      <li><span class="pill ok">holds</span><div><b>White River Canyon avalanches locate to 1.3–1.7 km</b> <span class="muted">(three Hood events, 2024–2025), in line with the ESEC median.</span></div></li>
      <li><span class="pill wip">tail</span><div><b>The three errors over 5 km are the section 26 failure modes.</b> <span class="muted">Hood, 23 Dec 2021 (D4): v3 picks four stations, the locator fits them exactly and puts the source 9 km away (onset median 6.5 km). St Helens, 9 Mar 2023: 15–16 stations picked, but the onsets from 1 to 15 km fall within about 4 s, so the speed sits on its 3.5 km/s bound. Hood crater (NWAC report of 22 Feb 2024, signal 23 Feb): picks at only 3 stations, so only env-loc (3 stations) locates it.</span></div></li>
      <li><span class="pill no">gap</span><div><b>The biggest Hood avalanches are detected but not located.</b> <span class="muted">D4.5 (17 Jan 2024), D4 (14 Mar 2026) and D3.5 (28 Feb 2022) give long emergent signals that the picker marks at 3 stations or fewer, or not consistently. As in sections 26–27, picking, not the locator, limits what can be located.</span></div></li>
      <li><span class="pill wip">reference</span><div><b>The pin is not a point source.</b> <span class="muted">NWAC observers pin the start zone or the path. Where NWAC gives the vertical fall, these D3–D4 avalanches dropped 300–1,400 m, so their paths run roughly 0.5–3 km, and errors under about 2 km are within the reference itself.</span></div></li>
      <li><span class="pill wip">small n</span><div><b>Eight events.</b> <span class="muted">Enough to say the typical error holds on unseen avalanches, not enough to pin down the tail. More timed avalanches would need event times from the USGS for NWAC reports, or Wes's catalog after August 2025.</span></div></li>
    </ul>
  </div>

  <div class="cols">
    <figure class="xn-wf"><img src="{IMG_F1}" alt="Map and record section of the Hood avalanche of 23 Dec 2021"><figcaption>Hood, 23 Dec 2021 (Newton Clark Headwall, D4; Wes: 16:45 UTC). Only PALM, TIMB, BRSP and YOCR pick, almost at once; the v3 location lands 9 km south-west of the pin.</figcaption></figure>
    <figure class="xn-wf"><img src="{IMG_F2}" alt="Map and record section of the St Helens avalanche of 9 Mar 2023"><figcaption>St Helens, 9 Mar 2023 (D3, archived report 20:00 local). Picks from 1 to 15 km arrive within about 4 s; both pick locations land north-north-east of the pin, v4 at 15 km, v3 at 5.5 km.</figcaption></figure>
  </div>

  <div class="card"><h3>Sources checked for independent locations</h3>
    <div class="tw"><table><thead><tr><th>Source</th><th>What it has</th><th>Used</th></tr></thead><tbody>
      <tr><td>NWAC observations (<a href="https://nwac.us/observations/">nwac.us</a>, avalanche.org API)</td><td>{n_api} avalanche records, {api_span}: observer pin, D size, date; time rarely</td><td><span class="pill ok">yes</span></td></tr>
      <tr><td>NWAC avalanche reports 2021–2023 (Wayback Machine)</td><td>{n_arch} reports, {arch_span}, pins and sizes; nwac.us no longer serves them</td><td><span class="pill ok">yes</span></td></tr>
      <tr><td>Wes Thelen's surface-flow catalog (2010–Aug 2025)</td><td>UTC times and remarks, no coordinates; times 7 of the scored NWAC reports (5 by a link, confirmation or the only event in the window, 2 by remark)</td><td><span class="pill ok">timing</span></td></tr>
      <tr><td>NWAC public observations (Wayback, 3,473 pages)</td><td>Text locations only, no pin</td><td><span class="pill no">no</span></td></tr>
      <tr><td>ESEC (EarthScope)</td><td>Used in sections 19–27; no PNW event newer than those</td><td><span class="pill no">done</span></td></tr>
      <tr><td><a href="https://pnsn.org/earthquakes/exotic-events">PNSN exotic events</a></td><td>All volcano avalanches but 4 already in ESEC; those 4 have 2 stations or channel-scale debris flows</td><td><span class="pill no">no</span></td></tr>
      <tr><td>NASA Global Landslide Catalog (2007–2017)</td><td>Near the volcanoes: small road slides or ESEC events, location accurate to 1–5 km</td><td><span class="pill no">no</span></td></tr>
      <tr><td>NASA COOLR</td><td>Feature services offline (Oct 2026)</td><td><span class="pill no">no</span></td></tr>
      <tr><td><a href="https://www.sciencebase.gov/catalog/item/671eef1fd34ed0f827ea9f12">USGS landslide inventories v3</a> (incl. WA DNR, OR DOGAMI)</td><td>Dated records near the volcanoes are ESEC copies or carry only a year (lidar mapping)</td><td><span class="pill no">no</span></td></tr>
      <tr><td>NWAC at Baker, Adams, Glacier Peak</td><td>31 avalanches of D2.5+ at Baker alone, but 1–3 stations within 20 km</td><td><span class="pill no">no</span></td></tr>
    </tbody></table></div>
  </div>

  <p class="muted small"><b>Method.</b> Candidates: NWAC records at Rainier, St Helens and Hood of D2.5 or more (D2 when Wes confirms a larger signal), one avalanche, pin within 20 km of the summit, a specific place name or a photo. Each is searched ±15–60 min around its time on the vertical channels of every operating station within 15 km of the summit: 1–8 Hz, 10 s RMS envelope over its 1 h running median, the third-largest station SNR smoothed over 30 s, at least 30 s above 2, ComCat earthquakes removed. The NWAC pin is never used to find or pick the event. Waveforms: EarthScope FDSN from 2023, PNWstore before. AmpLoc is not run: it covers Rainier only, and no Rainier avalanche could be timed (the one NWAC observation Wes links is pinned where the observer stood). Scripts: <code>scripts/nwac_fetch.py</code>, <code>nwac_archive_fetch.py</code>, <code>nwac_events.py</code>, <code>nwac_fetch_waveforms.py</code>, <code>nwac_onset.py</code>, <code>nwac_wide.py</code>, <code>nwac_loc.py</code>, <code>nwac_eval.py</code>; results <code>data/nwac_loc/summary.csv</code>.</p>
</section>
<script>
addEventListener('DOMContentLoaded',()=>{{
  const X={json.dumps(CH, separators=(',', ':'))};
  const svg=document.getElementById('c-xn');if(!svg)return;
  const NS='http://www.w3.org/2000/svg',el=(t,a,p)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}};
  const W=960,Hh=230,m={{l:170,r:24,t:18,b:40}};
  const lx=v=>Math.log10(v),x0=lx(0.1),x1=lx(40),xs=v=>m.l+(lx(Math.min(Math.max(v,0.1),40))-x0)/(x1-x0)*(W-m.l-m.r);
  const rows=[['ESEC, '+X.esec.length+' events',X.esec.map(d=>[d[0],d[1],2])],['NWAC, '+X.nwac.length+' events',X.nwac]];
  const yr=[78,150];
  [0.1,0.3,1,3,10,30].forEach(t=>{{el('line',{{x1:xs(t),x2:xs(t),y1:m.t,y2:Hh-m.b,class:'grid'}},svg);el('text',{{x:xs(t),y:Hh-m.b+16,'text-anchor':'middle'}},svg).textContent=t}});
  el('line',{{x1:xs(5),x2:xs(5),y1:m.t,y2:Hh-m.b,stroke:'var(--muted)','stroke-dasharray':'4 4'}},svg);
  el('text',{{x:xs(5)+4,y:m.t+10}},svg).textContent='5 km';
  el('text',{{x:(m.l+W-m.r)/2,y:Hh-4,'text-anchor':'middle'}},svg).textContent='km from the reference location (log scale)';
  rows.forEach(([lab,pts],i)=>{{
    const y=yr[i];el('text',{{x:m.l-12,y:y+4,'text-anchor':'end',class:'lbl'}},svg).textContent=lab;
    const s=pts.map(p=>p[0]).sort((a,b)=>a-b),md=s.length%2?s[(s.length-1)/2]:(s[s.length/2-1]+s[s.length/2])/2;
    pts.forEach((p,k)=>{{const jy=y+((k%5)-2)*5;const col=i?'var(--gau)':'var(--pn)',hollow=i&&p[2]===0;
      el('circle',{{cx:xs(p[0]),cy:jy,r:5,fill:hollow?'var(--surface)':col,stroke:hollow?col:'var(--surface)','stroke-width':hollow?2:1.5,'fill-opacity':i?1:.8}},svg);
      const h=el('circle',{{cx:xs(p[0]),cy:jy,r:9,fill:'transparent'}},svg);h.addEventListener('mousemove',e=>showTip(e,`<b>${{p[1]}}</b><br>${{p[0].toFixed(2)}} km${{i&&p[2]===0?' · Wes remark match':''}}`));h.addEventListener('mouseleave',hideTip)}});
    el('line',{{x1:xs(md),x2:xs(md),y1:y-18,y2:y+18,stroke:'var(--fg)','stroke-width':2}},svg);
    el('text',{{x:xs(md),y:y-22,'text-anchor':'middle',class:'lbl'}},svg).textContent='median '+md.toFixed(1)+' km';
  }});
}});
</script>
'''
open(f'{H}/xnwac_section.html', 'w').write(out)
print(len(out), 'bytes;', len(located), 'located of', len(found), 'found;', n_timed, 'timed candidates; median', round(n_med, 2))
