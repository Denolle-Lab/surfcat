"""Dashboard section #xdiag (15 Oct, Marine item 3): one time reference for picks, envelopes
and envelope cross-correlation; onset vs strongest-radiation locations. Reads
data/esec_loc/diag/{lag_compare,locations_all,env_times}.csv (scripts/esec_diag.py env|compare|figures),
copies a few standard figures to docs/figures/xdiag_<id>.png and writes xdiag_section.html for
build.py (__XDIAG__)."""
import html
import os
import shutil

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser('~/surfcat/data/esec_loc')
G = os.path.expanduser('~/surfcat/docs/figures')
lc = pd.read_csv(f'{D}/diag/lag_compare.csv')
la = pd.read_csv(f'{D}/diag/locations_all.csv')
ev = pd.read_csv(f'{D}/events.csv').set_index('eventid')
esc = html.escape

# ---- 1. what XCOR lags are -----------------------------------------------------------------
LAGS = [('analyst', 'analyst pick'), ('a4_used', 'v4 pick (kept in the location)'), ('a4', 'v4 best pick (any)'),
        ('env_onset', 'envelope onset'), ('env_centroid', 'envelope centroid'), ('env_peak', 'envelope peak')]
lag_rows, lag = '', {}
for k, lab in LAGS:
    d = lc.dropna(subset=[f'd_{k}'])
    r = (d.lag - d[f'd_{k}']).abs()
    lag[k] = dict(n=len(d), med=r.median(), w2=np.mean(r <= 2), cor=np.corrcoef(d.lag, d[f'd_{k}'])[0, 1])
    best = k in ('analyst', 'a4_used')
    cls = ' class="best"' if best else ''
    lag_rows += (f'<tr{cls}><td>{lab}</td><td class="r num">{len(d)}</td><td class="r num">{r.median():.1f}</td>'
                 f'<td class="r num">{np.mean(r <= 2):.0%}</td><td class="r num">{lag[k]["cor"]:.2f}</td></tr>')

# ---- 2. every location ---------------------------------------------------------------------
M = [('analyst', 'analyst picks', 'onset'), ('a4', 'v4 picks', 'onset'), ('env_onset', 'envelope onsets', 'onset'),
     ('enveloc', 'env-loc (XCOR)', 'whole envelope, behaves like onset'), ('amp_first', 'AmpLoc first 15 s window', 'early amplitude'),
     ('amp_max', 'AmpLoc strongest window (used)', 'strongest amplitude'), ('env_centroid', 'envelope centroids', 'energy-weighted time'),
     ('env_peak', 'envelope peaks', 'strongest radiation')]
med = la.groupby('method').err_km.median()
cnt = la.groupby('method').eventid.nunique()
loc_rows = ''.join(f'<tr><td>{lab}</td><td class="muted">{what}</td><td class="r num">{cnt.get(m, 0)}</td><td class="r num">{med.get(m, np.nan):.1f}</td></tr>'
                   for m, lab, what in M)


def km(a, b, e):
    x1 = (a.lon - e.longitude) * 111.32 * np.cos(np.radians(e.latitude)); y1 = (a.lat - e.latitude) * 110.57
    x2 = (b.lon - e.longitude) * 111.32 * np.cos(np.radians(e.latitude)); y2 = (b.lat - e.latitude) * 110.57
    return float(np.hypot(x1 - x2, y1 - y2))


SEP = [('a4', 'env_onset'), ('a4', 'enveloc'), ('enveloc', 'env_onset'), ('a4', 'env_peak'), ('enveloc', 'env_peak'),
       ('env_onset', 'env_peak'), ('amp_first', 'amp_max'), ('amp_max', 'env_peak')]
LAB = {m: lab for m, lab, _ in M}
sep, sep_rows = {}, ''
for a, b in SEP:
    d = []
    for eid, g in la.groupby('eventid'):
        g = g.set_index('method')
        if a in g.index and b in g.index:
            d.append(km(g.loc[a], g.loc[b], ev.loc[eid]))
    sep[(a, b)] = (len(d), float(np.median(d)))
    sep_rows += f'<tr><td>{LAB[a]} ↔ {LAB[b]}</td><td class="r num">{len(d)}</td><td class="r num">{np.median(d):.1f}</td></tr>'

# ---- 3. figures ----------------------------------------------------------------------------
FIGS = [(176, 'Carbon Glacier snow avalanche: v4 off by 11 km from two impossible early picks'),
        (177, 'Liberty Cap rock/ice fall: every method agrees'),
        (179, 'Sunset Amphitheater: v4 and AmpLoc agree with each other, 15 km from ESEC'),
        (320, 'Tahoma Creek debris flow 2023: minutes-long moving source'),
        (178, 'Tahoma Creek outburst flood 2019'),
        (168, 'Mount St Helens 2 avalanche: two deposits'),
        (333, 'Shoestring Notch: ESEC point itself from a seismic amplitude location'),
        (335, 'Emmons Glacier avalanche: clipped at RCS, all agree')]
for eid, _ in FIGS:
    shutil.copy(f'{D}/diag/figures/{eid}.png', f'{G}/xdiag_{eid}.png')
opts = ''.join(f'<option value="{eid}">{eid} · {esc(t)}</option>' for eid, t in FIGS)
imgs = ''.join(f'<img src="figures/xdiag_{eid}.png" data-ev="{eid}" alt="ESEC {eid} standard diagnostic figure"{"" if k == 0 else " hidden"} style="width:100%;border-radius:4px;background:#fff">'
               for k, (eid, _) in enumerate(FIGS))

a4p = la[(la.method == 'a4')].set_index('eventid').err_km
sec = f'''<!-- ===================== 15 OCT: ITEM 3, ONE TIME REFERENCE ===================== -->
<section id="xdiag">
  <div class="head"><div class="eyebrow">23 · Latest · 15 Oct</div><h2>env-loc locates the start of an event, like the picks; the strongest shaking sits several km away</h2>
  <p class="muted">Marine (15 Oct) item 3: plot every method on the same station order and the same time reference, check what the envelope lags in env-loc are measured from, and separate where an event starts from where it radiates most strongly. For every event the envelopes are rebuilt exactly as env-loc builds them (1–8 Hz, 0.2 Hz smoothing), and per station three times are read off, all in seconds from the ESEC start: the <b>onset</b> (first time the envelope rises 20% of the way from its noise level to its peak), the <b>peak</b>, and the <b>centroid</b> (energy-weighted mean time). The onsets, peaks and centroids are then each located with the same grid locator as the picks (DEM surface, 1.5–3.5 km/s, 20 km station cut, 3 s outlier loop).</p></div>
  <div class="card tw"><h3 style="margin-bottom:8px">What time each method uses</h3><table><thead><tr><th>Method</th><th>Time information</th><th>Window</th></tr></thead><tbody>
    <tr><td>v4 / analyst picks</td><td>absolute first-arrival time at each station</td><td>picks searched −60…+150 s</td></tr>
    <tr><td>env-loc (XCOR)</td><td>only <i>relative</i> lags between station pairs, from cross-correlating whole envelopes; no origin time</td><td>−10…+190 s (−20…+200 s, 10 s trimmed each end)</td></tr>
    <tr><td>AmpLoc</td><td>no times; amplitude decay with distance, in 15 s windows. The event location is the window with the largest amplitude</td><td>8 windows of 15 s from −6 s to +114 s</td></tr>
  </tbody></table></div>
  <div class="keys">
    <div class="key"><div class="v num">{lag["analyst"]["med"]:.1f}<small>s</small></div><div class="l">Median gap between an env-loc pair lag and the same pair's analyst-pick difference (correlation {lag["analyst"]["cor"]:.2f}, {lag["analyst"]["n"]} pairs). Against envelope-peak differences: {lag["env_peak"]["med"]:.1f} s.</div></div>
    <div class="key"><div class="v num">{med["env_onset"]:.1f} / {med["env_peak"]:.1f}<small>km</small></div><div class="l">Median distance from ESEC when locating from envelope onsets / envelope peaks.</div></div>
    <div class="key"><div class="v num">{sep[("env_onset", "env_peak")][1]:.1f}<small>km</small></div><div class="l">Median separation between the onset and the peak location of the same event ({sep[("env_onset", "env_peak")][0]} events).</div></div>
  </div>
  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">env-loc pair lags against each kind of time difference</h3><table><thead><tr><th>Compared with</th><th class="r">Pairs</th><th class="r">Median |gap| s</th><th class="r">≤ 2 s</th><th class="r">Corr.</th></tr></thead><tbody>{lag_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Every station pair env-loc gives weight to, {lc.eventid.nunique()} events. The lag is t<sub>j</sub> − t<sub>i</sub>; the sign was checked against the analyst picks. "Any" v4 best pick includes noise picks at stations that did not record the event; the kept picks are the ones the locator used.</p></div>
    <div class="card tw"><h3 style="margin-bottom:8px">Every location, distance from ESEC</h3><table><thead><tr><th>From</th><th>Uses</th><th class="r">Events</th><th class="r">Median km</th></tr></thead><tbody>{loc_rows}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Each method's own set of located events, so medians are not paired. AmpLoc only at Mount Rainier.</p></div>
  </div>
  <div class="card tw"><h3 style="margin-bottom:8px">How far apart the methods put the same event</h3><table><thead><tr><th>Pair</th><th class="r">Events</th><th class="r">Median separation km</th></tr></thead><tbody>{sep_rows}</tbody></table></div>
  <ul class="find">
    <li><span class="pill ok">answer</span><div><b>env-loc lags are onset differences.</b> <span class="muted">The pair lags follow the analyst-pick differences ({lag["analyst"]["med"]:.1f} s median gap, {lag["analyst"]["w2"]:.0%} within 2 s) and the kept v4 picks ({lag["a4_used"]["med"]:.1f} s), not the envelope peaks ({lag["env_peak"]["med"]:.1f} s) or centroids ({lag["env_centroid"]["med"]:.1f} s). The smoothed envelopes correlate best on their rising edge, so env-loc acts as an onset locator. Picks and env-loc therefore are not independent checks: they measure the same thing, and their agreement (median {sep[("a4", "enveloc")][1]:.1f} km apart) says little about whether the start was found correctly.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>The strongest shaking is located several km from the start.</b> <span class="muted">Peak-time locations are {sep[("env_onset", "env_peak")][1]:.1f} km from onset locations (median) and {med["env_peak"]:.1f} km from ESEC, against {med["env_onset"]:.1f} km for onsets. This fits flows that keep moving after they start (avalanches, Tahoma Creek floods), but peak times are also less precise: emergent, multi-pulse envelopes and site effects move the peak by seconds, and a moving source has no single point. Treat the peak location as a hint, not a measurement.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>AmpLoc's chosen window is close to its first window.</b> <span class="muted">Strongest vs first 15 s window: {sep[("amp_first", "amp_max")][1]:.1f} km apart (median, {sep[("amp_first", "amp_max")][0]} events), and the strongest window is closer to ESEC ({med["amp_max"]:.1f} vs {med["amp_first"]:.1f} km). AmpLoc and the envelope-peak locations are still {sep[("amp_max", "env_peak")][1]:.1f} km apart, so "strongest radiation" is not pinned down yet; item 4 (SNR weighting) targets this.</span></div></li>
    <li><span class="pill no">fault</span><div><b>Some large errors are plain noise picks.</b> <span class="muted">ESEC 176: v4 picks LON and LO2 (13 km away) about 1 s <i>before</i> stations 2–5 km away, which is impossible for one source; the analyst does not pick them and gets 1.3 km. The aligned figure makes this visible at a glance. A check that rejects picks earlier than closer stations' picks would catch it.</span></div></li>
  </ul>
  <div class="card"><div class="xl-ctl" style="margin-bottom:10px"><label class="xl-meta" for="xd-ev">Event</label><select id="xd-ev">{opts}</select></div>
    <div id="xd-imgs">{imgs}</div>
    <p class="muted tiny" style="margin-top:8px">Standard figure, the same for every event. Left: Z 1–20 Hz, stations ordered by distance to ESEC (grey label = no pick by any method); picks red v4, blue v3, black analyst, thick = used. Middle: the env-loc envelope on the same time axis, ▲ onset, ▼ peak, grey = dropped by env-loc's SNR test; blue bar on top = AmpLoc's 15 s windows, dark = the one it uses. Right: 30 km map with ESEC (star), every location, and the AmpLoc window-by-window track. All 49 events: <code>data/esec_loc/diag/figures/</code>.</p></div>
  <p class="muted tiny">Sources: <code>scripts/esec_diag.py</code> (env: envelope times and XCOR pair lags; compare; figures), outputs in <code>data/esec_loc/diag/</code>.</p>
</section>
<script>
addEventListener('DOMContentLoaded',()=>{{const s=document.getElementById('xd-ev');if(!s)return;s.onchange=()=>document.querySelectorAll('#xd-imgs img').forEach(i=>i.hidden=i.dataset.ev!==s.value)}});
</script>
'''
open(f'{H}/xdiag_section.html', 'w').write(sec)
print(len(sec), {k: round(v['med'], 2) for k, v in lag.items()}, med.round(2).to_dict())
