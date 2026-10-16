"""Dashboard section #xamp (16 Oct, Marine 15 Oct item 4): SNR-weighted AmpLoc, AmpLoc window
length (5-30 s), and a data-driven event end. Reads
  data/esec_loc/amploc_snr[_w<W>]/windows.csv   (scripts/esec_amploc_snr.py [--csv ... --tag w<W>])
  data/esec_loc/amploc_win/{compare,track_176}.csv (scripts/esec_amploc_wincompare.py)
and writes xamp_section.html for build.py (__XAMP__)."""
import json
import os

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser('~/surfcat/data/esec_loc')
WINS = [5, 10, 15, 20, 30]
win = {w: pd.read_csv(f'{D}/amploc_snr{"" if w == 15 else f"_w{w}"}/windows.csv') for w in WINS}
cmp_ = pd.read_csv(f'{D}/amploc_win/compare.csv')
trk = pd.read_csv(f'{D}/amploc_win/track_176.csv')
ev = pd.read_csv(f'{D}/events.csv')
ev['dur'] = (pd.to_datetime(ev.endtime, format='%Y_%m_%d %H%M%S') - pd.to_datetime(ev.start)).dt.total_seconds()
d15 = win[15]


# ---- 1. weighting at 15 s, paired with unweighted ---------------------------------------------
def strongest(d):
    out = {}
    for (eid, sc), g in d.groupby(['eventid', 'scheme']):
        g = g.sort_values('t_start')
        m = g.loc[g.amp.idxmax()]
        later = g[(g.t_start > m.t_start) & g.x.notna()]
        out[(eid, sc)] = (m.get('err_km', np.nan),
                          float(np.hypot(later.x - m.x, later.y - m.y).max()) if len(later) and pd.notna(m.x) else np.nan)
    return out


S = strongest(d15)
eids = sorted({e for e, _ in S})
SCH = [('lnsnr', 'weight ln SNR'), ('gate2', 'keep only SNR ≥ 2'), ('lnsnr_valid', 'ln SNR, and skip windows with < 5 stations at SNR ≥ 2')]
w_rows, wt = '', {}
for sc, lab in SCH:
    e1 = [e for e in eids if pd.notna(S[(e, 'none')][0]) and pd.notna(S.get((e, sc), (np.nan,))[0])]
    e2 = [e for e in e1 if pd.notna(S[(e, 'none')][1]) and pd.notna(S[(e, sc)][1])]
    a0, a1 = np.median([S[(e, 'none')][0] for e in e1]), np.median([S[(e, sc)][0] for e in e1])
    b0, b1 = (np.median([S[(e, 'none')][1] for e in e2]), np.median([S[(e, sc)][1] for e in e2])) if e2 else (np.nan, np.nan)
    wt[sc] = dict(n=len(e1), a0=a0, a1=a1, nd=len(e2), b0=b0, b1=b1)
    w_rows += (f'<tr><td>{lab}</td><td class="r num">{len(e1)}</td><td class="r num">{a0:.1f} → {a1:.1f}</td>'
               f'<td class="r num">{len(e2)}</td><td class="r num">{b0:.1f} → {b1:.1f}</td></tr>')
pw = d15.pivot_table(index=['eventid', 'win'], columns='scheme', values='err_km')
snr_w = d15[d15.scheme == 'none'].set_index(['eventid', 'win']).med_snr
q = pw[['none', 'lnsnr']].dropna().join(snr_w)
bins = [(0, 1.5, 'median SNR ≤ 1.5 (little signal)'), (1.5, 3, '1.5–3'), (3, 1e9, '> 3 (clear signal)')]
snr_rows, lowsnr = '', None
for lo, hi, lab in bins:
    z = q[(q.med_snr > lo) & (q.med_snr <= hi)]
    if lo == 0:
        lowsnr = (len(z), z.none.median(), z.lnsnr.median())
    snr_rows += f'<tr><td>{lab}</td><td class="r num">{len(z)}</td><td class="r num">{z.none.median():.1f}</td><td class="r num">{z.lnsnr.median():.1f}</td></tr>'
n_rain = d15.eventid.nunique()
nsta = d15[d15.scheme == 'none'].groupby('eventid').n_sta.max()

# ---- 2. window length -------------------------------------------------------------------------
c = cmp_.set_index(['win_s', 'scheme'])
n_common = int(c.loc[(15, 'none'), 'n_events'])
len_rows = ''
for w in WINS:
    a, b = c.loc[(w, 'none')], c.loc[(w, 'lnsnr')]
    nwin = int(win[w][win[w].scheme == 'none'].groupby('eventid').size().median())
    cls = ' class="best"' if w == 15 else ''
    len_rows += (f'<tr{cls}><td class="num">{w} s{" (as run)" if w == 15 else ""}</td><td class="r num">{nwin}</td><td class="r num">{a.err_max:.1f}</td>'
                 f'<td class="r num">{b.err_max:.1f}</td><td class="r num">{a.drift:.1f}</td><td class="r num">{b.drift:.1f}</td></tr>')
em = {w: (c.loc[(w, 'none'), 'err_max'], c.loc[(w, 'lnsnr'), 'err_max']) for w in WINS}


# ---- 3. data-driven event end ---------------------------------------------------------------
def ends(w, k):
    d = win[w][win[w].scheme == 'gate2']                                 # n_weighted = stations at SNR >= 2
    short = ev[ev.dur <= 110]
    rows = []
    for eid, g in d[d.eventid.isin(short.eventid)].groupby('eventid'):
        g = g.sort_values('t_start')
        on, i = (g.n_weighted >= k).values, int(g.amp.values.argmax())
        if not on[i]:
            continue
        while i + 1 < len(g) and on[i + 1]:
            i += 1
        rows.append(dict(eventid=eid, end=g.t_start.values[i] + w))
    r = pd.DataFrame(rows).merge(short[['eventid', 'dur']], on='eventid')
    df = r.end - r.dur
    return dict(n=len(r), dmed=df.median(), within=float(np.mean(df.abs() <= w + 5)), cor=np.corrcoef(r.end, r.dur)[0, 1], worst=df.abs().max())


end_rows, E = '', {}
for w in (5, 10, 15):
    for k in (2, 3):
        E[(w, k)] = x = ends(w, k)
        end_rows += (f'<tr><td class="num">{w} s</td><td class="r num">{k}</td><td class="r num">{x["n"]}</td><td class="r num">{x["dmed"]:+.0f}</td>'
                     f'<td class="r num">{x["within"]:.0%}</td><td class="r num">{x["cor"]:.2f}</td><td class="r num">{x["worst"]:.0f}</td></tr>')
n_long = int((ev[ev.eventid.isin(d15.eventid)].dur > 110).sum())

# ---- chart data: ESEC 176 track ------------------------------------------------------------
T = {str(w): {sc: [[float(r.t_start), round(float(r.err_km), 2), round(float(r.med_snr), 2)] for r in g.sort_values('t_start').itertuples() if pd.notna(r.err_km)]
              for sc, g in trk[trk.win_s == w].groupby('scheme')} for w in WINS}
end176 = float(ev.set_index('eventid').loc[176, 'dur'])

sec = f'''<!-- ===================== 16 OCT: ITEM 4, SNR-WEIGHTED AMPLOC ===================== -->
<section id="xamp">
  <div class="head"><div class="eyebrow">24 · Latest · 16 Oct</div><h2>SNR weighting steadies AmpLoc while the event lasts; the late drift is AmpLoc locating noise after the event has ended</h2>
  <p class="muted">Marine (15 Oct) item 4: weight stations by signal-to-noise in AmpLoc's amplitude fit and test whether that stops the late-window drift, with the Carbon Glacier avalanche (ESEC 176) as the test case. Also asked here: is AmpLoc's 15 s window a good choice, and can the data tell when an event ends? AmpLoc's grid fit (ln A + B r = c + s ln r, 6 Hz, Q 200, β 3.5 km/s, 30 × 30 km grid on the summit) was re-run on the corrected station amplitudes and SNRs AmpLoc stores for every window, as a weighted least squares. Unweighted, the refit lands a median 0.26 km from AmpLoc's own solutions, so differences below come from the weights. {n_rain} Mount Rainier events (AmpLoc has station corrections only there); "error" = km from the ESEC location.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{wt["lnsnr"]["a0"]:.2f} → {wt["lnsnr"]["a1"]:.2f}<small>km</small></div><div class="l">AmpLoc's event location (its strongest 15 s window), unweighted → SNR-weighted, {wt["lnsnr"]["n"]} events. Weighting barely moves it: that window already has the clearest signal.</div></div>
    <div class="key"><div class="v num">{lowsnr[1]:.1f} → {lowsnr[2]:.1f}<small>km</small></div><div class="l">Windows with little signal (median SNR ≤ 1.5, {lowsnr[0]} windows): weighting halves the error.</div></div>
    <div class="key"><div class="v num">{min(v[0] for v in em.values()):.1f}–{max(v[0] for v in em.values()):.1f}<small>km</small></div><div class="l">Event-location error across window lengths 5–30 s ({n_common} events located at every length). No length is clearly better.</div></div>
    <div class="key"><div class="v num">{E[(15, 2)]["within"]:.0%}</div><div class="l">Short events (≤ 110 s) whose end, read from the data (≥ 2 stations at SNR ≥ 2), falls within one window of ESEC's end time.</div></div>
  </div>

  <div class="card"><div class="btns" role="group" aria-label="Window length" id="xa-w">{"".join(f'<button class="b" data-w="{w}" aria-pressed="{str(w == 15).lower()}">{w} s</button>' for w in WINS)}</div>
    <svg class="chart" id="c-xa" viewBox="0 0 960 300" role="img" aria-label="ESEC 176 AmpLoc distance from ESEC per window, unweighted and SNR-weighted" style="margin-top:8px"></svg>
    <div class="legend" style="margin-top:6px"><span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="var(--pn)" stroke-width="2" stroke-dasharray="5 3"/></svg>unweighted (AmpLoc as run)</span><span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="var(--accent)" stroke-width="2.5"/></svg>weighted by ln SNR</span><span><svg width="22" height="10"><line x1="11" y1="0" x2="11" y2="10" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="3 2"/></svg>ESEC end of event (+{end176:.0f} s)</span></div>
    <p class="muted tiny" style="margin-top:6px">ESEC 176, Carbon Glacier snow avalanche. One point per AmpLoc window, at its start time (the window's amplitude is the median envelope over the window that starts there). Hover a point for its median station SNR.</p></div>

  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">Weighting schemes, 15 s windows</h3><table><thead><tr><th>Scheme</th><th class="r">Events</th><th class="r">Event location km</th><th class="r">Events</th><th class="r">Late drift km</th></tr></thead><tbody>{w_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Unweighted → scheme, on the events both locate. Late drift = farthest later window from the strongest one. The gated schemes look stable partly because they locate fewer windows and fewer events.</p></div>
    <div class="card tw"><h3 style="margin-bottom:8px">Per window, by how much signal it has</h3><table><thead><tr><th>Window SNR</th><th class="r">Windows</th><th class="r">Unweighted km</th><th class="r">ln SNR km</th></tr></thead><tbody>{snr_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">15 s windows located both ways. Median SNR over the window's stations.</p></div>
  </div>
  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">AmpLoc window length</h3><table><thead><tr><th>Window</th><th class="r">Windows / event</th><th class="r">Error unweighted</th><th class="r">Error ln SNR</th><th class="r">Drift unweighted</th><th class="r">Drift ln SNR</th></tr></thead><tbody>{len_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Medians, km, over the {n_common} events located at every length; same span (−6 to +114 s), 6 Hz. The 15 s window is a default from the Rainier AmpLoc config, not a tested choice. AmpLoc's code assumes windows longer than 10 s (it reads one amplitude sample within ±5 s); for the 5 and 10 s runs that half-width was reduced in memory, the AmpLoc files are unchanged. ESEC 335 fails inside AmpLoc at 10, 20 and 30 s.</p></div>
    <div class="card tw"><h3 style="margin-bottom:8px">When does the event end? Data vs ESEC</h3><table><thead><tr><th>Window</th><th class="r">≥ stations at SNR ≥ 2</th><th class="r">Events</th><th class="r">Median end − ESEC s</th><th class="r">Within one window</th><th class="r">Corr.</th><th class="r">Worst s</th></tr></thead><tbody>{end_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Data end = end of the last window, counting on from the strongest one, in which at least that many stations have SNR ≥ 2. Only events ESEC lists as ≤ 110 s long: the other {n_long} of {n_rain} last longer than AmpLoc's 120 s span, up to hours, so their end cannot be seen. ESEC end times are themselves estimates read off seismograms.</p></div>
  </div>
  <ul class="find">
    <li><span class="pill ok">answer</span><div><b>Weighting fixes the windows with weak signal, not the ones with none.</b> <span class="muted">In ESEC 176 the unweighted location drifts from about 4 km to 8–10 km while the signal fades (15 s windows from +54 s, median SNR 1.3–1.5); weighted, it stays at 4.6–4.8 km until the event ends at +{end176:.0f} s. After that every station is at SNR ≈ 1 and both versions jump 11–17 km away; the weighted one is worse there, because the one or two stations that happen to sit slightly above the noise get all the weight. The final AmpLoc location (strongest window) hardly changes ({wt["lnsnr"]["a0"]:.2f} → {wt["lnsnr"]["a1"]:.2f} km).</span></div></li>
    <li><span class="pill wip">finding</span><div><b>The window length is not the lever.</b> <span class="muted">From 5 to 30 s the event-location error stays at {min(v[0] for v in em.values()):.1f}–{max(v[0] for v in em.values()):.1f} km unweighted and {min(v[1] for v in em.values()):.1f}–{max(v[1] for v in em.values()):.1f} km weighted, on {n_common} events: differences within what 13 events can resolve. Short windows are noisier (5 s unweighted is the worst, {em[5][0]:.1f} km) and gain most from weighting ({em[5][0]:.1f} → {em[5][1]:.1f} km); they also show the start more sharply in ESEC 176 (5 s windows from −1 to +19 s sit 1.5–4.3 km from ESEC). Drift grows with the number of windows, partly just because there are more windows to drift.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>An end-of-event rule works roughly, not reliably.</b> <span class="muted">With 15 s windows and "at least 2 stations at SNR ≥ 2", the data end is a median {E[(15, 2)]["dmed"]:+.0f} s from ESEC's end and within one window for {E[(15, 2)]["within"]:.0%} of {E[(15, 2)]["n"]} short events, but the correlation is only {E[(15, 2)]["cor"]:.2f} and the worst case is {E[(15, 2)]["worst"]:.0f} s off. Weighting decides how much each station counts; it cannot say that no station sees the event any more. That needs this separate rule.</span></div></li>
    <li><span class="pill no">caveat</span><div><b>Small sample.</b> <span class="muted">{n_rain} Rainier events, {n_common} at every window length, half of them with 6 or fewer AmpLoc stations (median {int(nsta.median())}); 6 Hz only. The ESEC locations of 327 and 332 were themselves set by an amplitude-based seismic location (section 22), so their errors are not independent of AmpLoc.</span></div></li>
    <li><span class="pill wip">next</span><div><b>Proposed AmpLoc setting:</b> <span class="muted">keep 15 s (10 s is as good), weight by ln SNR, and report a window as "no signal" instead of locating it when fewer than 2–3 stations reach SNR 2, which also gives the event's end. Run AmpLoc over the event's own duration instead of a fixed 120 s.</span></div></li>
  </ul>
  <p class="muted tiny">Sources: <code>scripts/esec_amploc_snr.py</code>, <code>esec_amploc_winsweep.py</code> (AmpLoc re-runs, amp_method_id 141–144 in the isolated DB), <code>esec_amploc_wincompare.py</code>; outputs in <code>data/esec_loc/amploc_snr*/</code> and <code>data/esec_loc/amploc_win/</code>.</p>
</section>
<script>
const XAMP={json.dumps(dict(T=T, end=end176), separators=(',', ':'))};
addEventListener('DOMContentLoaded',()=>{{
  const svg=document.getElementById('c-xa');if(!svg)return;const NS='http://www.w3.org/2000/svg',mk=(t,a,p)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}};
  let W='15';
  function draw(){{svg.innerHTML='';const Wd=960,Hd=300,m={{l:46,r:120,t:20,b:40}},d=XAMP.T[W];
    const xs=t=>m.l+(Wd-m.l-m.r)*(t+10)/130,Y=20,ys=v=>Hd-m.b-(Hd-m.t-m.b)*Math.min(v,Y)/Y;
    axes(svg,Wd,Hd,m,xs,ys,[0,20,40,60,80,100],[0,5,10,15,20],'window start, s from ESEC start','km from ESEC','ESEC 176 · '+W+' s windows',v=>v,v=>v);
    const xe=xs(XAMP.end);mk('line',{{x1:xe,x2:xe,y1:m.t,y2:Hd-m.b,stroke:'var(--muted)','stroke-width':1.5,'stroke-dasharray':'3 2'}},svg);
    mk('text',{{x:xe+4,y:m.t+10}},svg).textContent='event ends';
    [['none','var(--pn)','5 3',2,'unweighted'],['lnsnr','var(--accent)','',2.5,'ln SNR']].forEach(([k,c,da,sw,lab])=>{{const p=d[k]||[];if(!p.length)return;
      mk('path',{{d:p.map((q,i)=>(i?'L':'M')+xs(q[0])+','+ys(q[1])).join(''),fill:'none',stroke:c,'stroke-width':sw,'stroke-dasharray':da}},svg);
      p.forEach(q=>{{const ci=mk('circle',{{cx:xs(q[0]),cy:ys(q[1]),r:4.5,fill:c,stroke:'var(--surface)','stroke-width':2}},svg);
        const hit=mk('circle',{{cx:xs(q[0]),cy:ys(q[1]),r:10,fill:'transparent'}},svg);
        hit.addEventListener('mousemove',e=>showTip(e,`<b>${{lab}}</b> · window ${{q[0]>=0?'+':''}}${{q[0]}}…${{q[0]+(+W)}} s<br>${{q[1]}} km from ESEC${{q[1]>Y?' (off scale)':''}}<br>median station SNR ${{q[2]}}`));hit.addEventListener('mouseleave',hideTip)}});
      const l=p[p.length-1];mk('text',{{x:Wd-m.r+8,y:ys(l[1])+4,class:'lbl'}},svg).textContent=lab}});
  }}
  document.querySelectorAll('#xa-w button').forEach(b=>b.onclick=()=>{{W=b.dataset.w;document.querySelectorAll('#xa-w button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()}});
  draw();
}});
</script>
'''
open(f'{H}/xamp_section.html', 'w').write(sec)
print(len(sec), wt, lowsnr, em, E[(15, 2)])
