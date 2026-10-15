"""Dashboard section #xver (15 Oct): Marine items 1 (is the ESEC reference itself reliable?) and
2 (where do stations get lost?). Reads data/esec_loc/event_verification.csv
(scripts/esec_event_verify.py) and waveform_audit.csv (scripts/esec_waveform_audit.py), copies the
regenerated ESEC 176 figure to docs/figures/, and writes xver_section.html for build.py (__XVER__)."""
import html
import os
import shutil

import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser('~/surfcat/data/esec_loc')
v = pd.read_csv(f'{D}/event_verification.csv')
v = v[v.n_families > 0]
notes = pd.read_csv(os.path.expanduser('~/surfcat/data/reference/esec_notes.csv')).set_index('eventid')
a = pd.read_csv(f'{D}/waveform_audit.csv')
fig = next(f for f in os.listdir(f'{D}/figures') if f.endswith('esec176.png'))
shutil.copy(f'{D}/figures/{fig}', os.path.expanduser('~/surfcat/docs/figures/xver_esec176.png'))

G = {'agree': ('ok', 'all within 3 km'), 'mixed': ('wip', 'in between'), 'disagree': ('no', 'one ≥ 10 km off')}
REFP = {'top (source)': 'source (top)', 'no top/toe given': 'not given', 'neither': 'neither top nor toe'}
f1 = lambda x: '–' if pd.isna(x) else f'{x:.1f}'
esc = html.escape

# ---- item 1 ----
n = v.group.value_counts()
dis = v[v.group == 'disagree']
nis = v[v.name.str.match(r'Nisqually \d')]
nt = notes.reindex(v.eventid)


def basis(eid):
    r = notes.loc[eid] if eid in notes.index else None
    if r is None or r.n_notes == 0:
        return '<span class="muted">no note</span>'
    tags = [t for t, k in (('seismic location', 'seismic_loc'), ('imagery / photos', 'imagery_photo'), ('note says rough', 'stated_rough')) if r[k]]
    return f'<span title="{esc(str(r.notes))}">{", ".join(tags) or "report only"}</span>'


by_g = {g: nt[(v.set_index('eventid').group == g).values] for g in ['agree', 'mixed', 'disagree']}
seis = notes[notes.seismic_loc].index.tolist()
# what the ESEC notes say for the disagreeing events (summarised from data/reference/esec_notes.csv)
DIS_NOTES = [
    (176, 'Carbon Glacier', 'ESEC is inconsistent with itself: its crown (46.7204, −121.7795) is 16 km south of its own point (46.8676) although the runout is 1.6 km. Area and length come from a Facebook time-lapse video, "high uncertainty".'),
    (179, 'Sunset Amphitheater', 'Crown, toe and length "roughly estimated" from one photograph. v4 picks and AmpLoc both land at the same place 15 km south.'),
    (175, 'Mount Rainier debris flow', 'Placed "near headwaters of Tahoma Creek with a 3 km uncertainty which spans over other tributaries and further downstream".'),
    (178, 'Tahoma Creek 2019', 'Point = outburst initiation below the glacier; the flow bulked up several km below and deposited 6.5–7 km downstream.'),
    (320, 'Tahoma Creek 2023', 'Point = source at the South Tahoma Glacier; the main pulse lasted under 10 minutes and stopped between the suspension bridge and the old trailhead, km downstream.'),
    (168, 'Mount St Helens 2', 'No point given in the notes. Malone (PNSN): started "probably up high near the crater rim … perhaps as far as tree line"; deposits found in two places (Shoestring and Plains of Abraham).'),
    (291, 'Nisqually ice fall 2022', 'Located from new ice deposits in PlanetScope imagery, i.e. where the ice landed.'),
    (128, 'Ingraham Glacier', 'Geometry from climbing-ranger blog photos and Google Earth; no statement of which point the coordinates mark.'),
    (333, 'Shoestring Notch', 'The ESEC location itself came from an amplitude-based seismic location (Thelen), confirmed with photos.'),
]
dis_list = ''.join(f'<li><b>{eid} {esc(nm)}:</b> <span class="muted">{esc(t)}</span></li>' for eid, nm, t in DIS_NOTES)
rows = []
for g in ['agree', 'mixed', 'disagree']:
    for r in v[v.group == g].sort_values('fam_max_km').itertuples():
        rows.append(f'<tr><td><span class="pill {G[g][0]}">{g}</span></td><td class="num">{r.eventid}</td><td>{esc(r.name)}</td>'
                    f'<td>{esc(r.type)}</td><td class="r num">{r.otherdataquality1to5}</td><td class="r num">{r.locuncertKm:g}</td>'
                    f'<td>{REFP.get(r.ref_point, r.ref_point)}</td><td class="r num">{f1(r.err_a4)}</td><td class="r num">{f1(r.err_enveloc)}</td>'
                    f'<td class="r num">{f1(r.err_amploc)}</td><td class="r num">{f1(r.err_analyst)}</td><td>{basis(r.eventid)}</td></tr>')

# ---- item 2 ----
ORDER = [('not_operating', 'station not running at the time'), ('not_returned', 'running, but archive returned nothing'),
         ('no_z', 'no vertical channel'), ('gappy', 'less than half the pick window covered'),
         ('not_picked', 'good data, v4 made no pick'), ('picked_dropped', 'v4 picked, locator dropped it'),
         ('used', 'v4 pick used in the location')]
COL = {'not_operating': 'var(--pn)', 'not_returned': 'var(--bad)', 'no_z': 'var(--bad)', 'gappy': 'var(--bad)',
       'not_picked': 'var(--warn)', 'picked_dropped': 'var(--tri)', 'used': 'var(--accent)'}
cnt = a.stage.value_counts()
tot = len(a)
funnel = ''.join(
    f'<div class="xv-row"><span class="xv-lab">{lab}</span><span class="xv-bar"><i style="width:{100 * cnt.get(k, 0) / cnt.max():.1f}%;background:{COL[k]}"></i></span>'
    f'<span class="num xv-n">{cnt.get(k, 0)}</span></div>' for k, lab in ORDER)
bins = pd.cut(a.dist_km, [0, 10, 20, 30, 40], labels=['0–10', '10–20', '20–30', '30–40'])
ok = a.stage.isin(['not_picked', 'picked_dropped', 'used'])
dist_rows = ''.join(
    f'<tr><td class="num">{b} km</td><td class="r num">{int(((bins == b) & ok).sum())}</td>'
    f'<td class="r num">{a[(bins == b) & ok].a4_picked.mean():.0%}</td><td class="r num">{a[(bins == b) & ok].a4_used.mean():.0%}</td>'
    f'<td class="r num">{int(((bins == b) & a.stage.isin(["not_returned", "no_z", "gappy"])).sum())}</td></tr>'
    for b in bins.cat.categories)
nr = a[a.stage == 'not_returned']
top_nr = nr.groupby(['net', 'sta']).size().sort_values(ascending=False)
nr_list = ', '.join(f'{n_}.{s_} ({c})' for (n_, s_), c in top_nr.head(8).items())
located = set(pd.read_csv(f'{D}/locations.csv').query("variant == '3d_assoc' and err_km == err_km").eventid)
u = a[ok & a.eventid.isin(located)]
hidden = int((~u.in_figure).sum())
pr = a[ok].groupby(bins[ok]).a4_picked.mean()

sec = f'''<!-- ===================== 15 OCT: REFERENCE CHECK + MISSING WAVEFORMS ===================== -->
<style>
.xv-row{{display:grid;grid-template-columns:minmax(0,15em) 1fr 3.5em;gap:10px;align-items:center;font-size:.84rem;margin:5px 0}}
.xv-lab{{color:var(--muted)}}
.xv-bar{{height:14px;background:var(--sunk);border-radius:3px;overflow:hidden}}
.xv-bar i{{display:block;height:100%;border-radius:3px}}
.xv-n{{text-align:right}}
@media (max-width:600px){{.xv-row{{grid-template-columns:1fr 3em}}.xv-bar{{grid-column:1/-1;grid-row:2}}}}
</style>
<section id="xver">
  <div class="head"><div class="eyebrow">22 · 15 Oct</div><h2>Big disagreements come from moving flows, an ESEC entry error and noise picks, not from one cause; and 41% of usable stations were missing from our plots</h2>
  <p class="muted">Marine (15 Oct) items 1 and 2. <b>Item 1:</b> check what the catalog says about each reference location before treating it as truth. <b>Item 2:</b> find where stations are lost between "within 40 km" and "used in the location", and show waveforms even where there is no pick. Groups compare the three method families (v4 picks, env-loc, AmpLoc) with ESEC: <i>agree</i> = every family within 3 km (at least two families), <i>disagree</i> = at least one family 10 km or more off.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{n.get("agree", 0)} / {n.get("mixed", 0)} / {n.get("disagree", 0)}</div><div class="l">Events that agree / are in between / disagree, of {len(v)} with at least one location.</div></div>
    <div class="key"><div class="v num">{len(seis)}</div><div class="l">Events whose ESEC location was itself set by an amplitude-based seismic location (ESEC notes). Comparing AmpLoc with ESEC there is partly circular.</div></div>
    <div class="key"><div class="v num">{hidden}<small>of {len(u)}</small></div><div class="l">Stations with good data on located events that the old figures did not show, because no method picked them. Fixed.</div></div>
    <div class="key"><div class="v num">{cnt.get("not_returned", 0)}</div><div class="l">Station-event pairs where the station was running but the archive returned no data, of {tot} within 40 km.</div></div>
  </div>

  <h3 style="margin:22px 0 8px">Item 1 · Is the reference point reliable?</h3>
  <ul class="find">
    <li><span class="pill wip">method</span><div><b>Two checks.</b> <span class="muted">First the catalog fields: which point the ESEC coordinates match (crown/top = source, tip/toe = deposit, 0.1 km tolerance), quality and stated uncertainty. In the disagree group {int((dis.ref_point != "top (source)").sum())} of {len(dis)} give no top/toe or match neither, and {int((dis.otherdataquality1to5 <= 3).sum())} have quality 3/5 or lower. Then the per-event notes on the EarthScope ESEC portal (<code>&lt;id&gt;_DB.json</code>), which say how each location was found; saved in <code>data/reference/esec_notes.csv</code>. Missing top/toe alone does not make a point wrong; the notes say more.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>How the location was found does not separate the groups.</b> <span class="muted">Imagery or photos are the basis in {int(by_g["agree"].imagery_photo.sum())} of {len(by_g["agree"])} agree, {int(by_g["mixed"].imagery_photo.sum())} of {len(by_g["mixed"])} in-between and {int(by_g["disagree"].imagery_photo.sum())} of {len(by_g["disagree"])} disagree events; notes call the estimate rough or uncertain in {int(by_g["agree"].stated_rough.sum())}, {int(by_g["mixed"].stated_rough.sum())} and {int(by_g["disagree"].stated_rough.sum())}. Keyword flags from the note text, so treat as approximate.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>What the notes say for the disagreeing events.</b><ul class="muted" style="margin:6px 0 0;padding-left:18px">{dis_list}</ul><span class="muted">So the large errors have different causes: for the Tahoma Creek floods and the debris flow the ESEC point is the start of a flow that ran km downstream, so part of the difference can be real; 176 is an ESEC entry error plus early noise picks at LON and LO2 (below); 179 and 168 have rough or multiple sources.</span></div></li>
    <li><span class="pill no">caveat</span><div><b>{len(seis)} references are seismic, not independent.</b> <span class="muted">ESEC {", ".join(map(str, seis))}: the catalog location came from an amplitude-based seismic location, the same family as AmpLoc. One of them (333) is in the disagree group, two (327, 334) in agree.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>The stated uncertainty does not explain the errors.</b> <span class="muted">ESEC gives 0.1–3 km (median {dis.locuncertKm.median():g} km in the disagree group), far below 10–33 km. It describes the mapped point, not where the seismic energy came from.</span></div></li>
    <li><span class="pill no">caveat</span><div><b>The agree group is flattered.</b> <span class="muted">{len(nis[nis.group == "agree"])} of its {n.get("agree", 0)} events are the 2011 Nisqually sequence: same reference coordinates, same stations, and in the training data. Counted as one source, the agree group is about {n.get("agree", 0) - len(nis[nis.group == "agree"]) + 1} independent cases.</span></div></li>
    <li><span class="pill wip">next</span><div><b>Still to do for item 1:</b> <span class="muted">Report the ESEC 176 crown/point mismatch to the catalog maintainers; map every reference, crown and toe on glacier/drainage outlines (item 5).</span></div></li>
  </ul>
  <details class="card tw" style="margin-top:14px"><summary><b>All {len(v)} events</b> <span class="muted">(error in km from ESEC per method; – = not located)</span></summary>
  <table style="margin-top:10px"><thead><tr><th>Group</th><th>ESEC</th><th>Name</th><th>Type</th><th class="r">Quality</th><th class="r">Stated unc km</th><th>ESEC point is</th><th class="r">v4</th><th class="r">env-loc</th><th class="r">AmpLoc</th><th class="r">analyst</th><th>ESEC location from (hover for note)</th></tr></thead>
  <tbody>{"".join(rows)}</tbody></table></details>

  <h3 style="margin:26px 0 8px">Item 2 · Where do stations go?</h3>
  <div class="cols">
    <div class="card"><p class="muted tiny" style="margin:0 0 6px">Each of the {tot} station–event pairs within 40 km, by the first step it fails.</p>{funnel}</div>
    <div class="card tw"><table><thead><tr><th>Distance</th><th class="r">Good data</th><th class="r">v4 picked</th><th class="r">Used</th><th class="r">Data missing/bad</th></tr></thead><tbody>{dist_rows}</tbody></table>
    <p class="muted tiny" style="margin-top:8px">Good data = running, returned, vertical present, at least half the −60…+150 s window covered. Used = v4 pick kept in the final location (20 km station cut).</p></div>
  </div>
  <ul class="find" style="margin-top:14px">
    <li><span class="pill ok">fixed</span><div><b>The figures hid stations without a pick.</b> <span class="muted">The record section only drew stations that some method picked, so {hidden} of {len(u)} stations with good data on located events never appeared. The figures now show every station with a vertical channel, grey when no method picked it, orange when it has no data inside the plotted window. All 42 event figures were regenerated (example below).</span></div></li>
    <li><span class="pill ok">answer</span><div><b>Truly missing data is rare.</b> <span class="muted">Most stations within 40 km were simply not running yet ({cnt.get("not_operating", 0)} of {tot}; the station list is today's network). Only {cnt.get("not_returned", 0)} pairs were running but returned nothing, mostly {nr_list}; another {cnt.get("no_z", 0) + cnt.get("gappy", 0)} had no vertical or big gaps. No station was lost for missing coordinates.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>The real loss is at the picker.</b> <span class="muted">Of the stations with good data, v4 picks {pr.iloc[0]:.0%} at 0–10 km, {pr.iloc[1]:.0%} at 10–20 km and {pr.iloc[2:].mean():.0%} beyond. {cnt.get("not_picked", 0)} good stations get no pick, and {cnt.get("picked_dropped", 0)} picks are dropped by the 20 km cut or as outliers.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>ESEC 176 (Carbon Glacier):</b> <span class="muted">with all stations visible, v4's 10.9 km error comes from early picks at LON and LO2 (about −1 s, on a noisy part of the trace) pulling the fit south; the analyst location, without those two, is 1.3 km off. This feeds item 3 (onset vs later radiation) and item 4 (SNR weighting).</span></div></li>
  </ul>
  <figure class="card" style="margin-top:14px"><img src="figures/xver_esec176.png" alt="ESEC 176 Carbon Glacier: map and record section with all stations" style="width:100%;border-radius:4px;background:#fff">
    <figcaption class="muted tiny">ESEC 176, regenerated. Map: green = pick used, white = picked but dropped, grey = data but no pick. Record section: every station with a vertical, ordered by distance to ESEC, Z 1–20 Hz; grey label = no pick by any method, orange = no data in the window.</figcaption></figure>
  <p class="muted tiny" style="margin-top:10px">Sources: <code>data/esec_loc/event_verification.csv</code> (<code>scripts/esec_event_verify.py</code>), <code>data/esec_loc/waveform_audit.csv</code> (<code>scripts/esec_waveform_audit.py</code>; operating = an HH/BH/EH channel epoch covering the event in the FDSN inventory, cached in <code>inventory_hh.xml</code>).</p>
</section>
'''
open(f'{H}/xver_section.html', 'w').write(sec)
print(len(sec), dict(n), hidden, len(u))
