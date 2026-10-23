"""Dashboard section #xdrain (16 Oct, Marine 15 Oct item 5): reference and estimated locations on
glaciers, HUC-12 subwatersheds and HUC-10 river basins; since 23 Oct also the 17 Oct item 1
combined locations (median / sum / product of the onset, peak-centroid and all-method sets). Reads
  data/esec_loc/drainage/{points,relations}.csv   (scripts/esec_drainage.py)
  data/esec_loc/drainage/combined_{points,relations}.csv   (scripts/esec_drainage.py combined)
  data/esec_loc/combine/locations.csv   (scripts/esec_combine.py: the methods in each combination)
  data/reference/geo/<cluster>_{huc12,glacier,huc10}.geojson   (USGS National Map, cached by it)
and writes xdrain_section.html for build.py (__XDRAIN__).

Run in the `surface` env (shapely, pyproj):
    ~/miniconda3/envs/surface/bin/python docs/dash_src/xdrain_export.py
"""
import json
import os

import numpy as np
import pandas as pd
from shapely.geometry import box, shape
from shapely.ops import transform

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser('~/surfcat/data/esec_loc')
GEO = os.path.expanduser('~/surfcat/data/reference/geo')
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959),
           'baker': (48.7768, -121.8144)}
VOLC = {'rainier': 'Mount Rainier', 'sthelens': 'Mount St Helens', 'hood': 'Mount Hood', 'baker': 'Mount Baker'}
M = ['a4', 'a3', 'analyst', 'enveloc', 'amp_max', 'env_onset', 'env_peak']          # methods shown (as in section 23)
LAB = {'a4': 'v4 picks', 'a3': 'v3 picks', 'analyst': 'analyst picks', 'enveloc': 'env-loc', 'amp_max': 'AmpLoc (strongest window)',
       'env_onset': 'envelope onsets', 'env_peak': 'envelope peaks', 'top': 'ESEC top', 'toe': 'ESEC toe', 'esec': 'ESEC point'}
SETS = {'onset': 'onset', 'centroid': 'peak / centroid', 'everything': 'all-method'}
SETG = {'onset': 'Onset group', 'centroid': 'Peak / centroid group', 'everything': 'All methods'}
CM = [f'{s}_{h}' for s in SETS for h in ('median', 'sum', 'product')]        # combined locations (17 Oct item 1)
LAB.update({k: f'{SETS[k.split("_")[0]]} {k.split("_")[1]}'.capitalize() for k in CM})
MLAB = {**LAB, 'env_centroid': 'envelope centroids'}                            # methods inside a combination
BADGE = {'median': 'M', 'sum': 'Σ', 'product': 'Π'}
REL = ['same', 'downstream', 'upstream', 'other drainage']
FAR = 5.0

P = pd.concat([pd.read_csv(f'{D}/drainage/{n}points.csv', dtype={'huc12': str, 'tohuc': str}) for n in ('', 'combined_')], ignore_index=True)
R = pd.concat([pd.read_csv(f'{D}/drainage/{n}relations.csv') for n in ('', 'combined_')], ignore_index=True)
ev = pd.read_csv(f'{D}/events.csv')
P = P[P.kind.isin(M + CM + ['esec', 'top', 'toe'])]
R = R[R.kind.isin(M + CM + ['top', 'toe'])]
cmb = pd.read_csv(f'{D}/combine/locations.csv')
cmb = cmb[cmb['set'].isin(SETS)].assign(kind=lambda d: d['set'] + '_' + d.how)
n_meth = cmb[cmb.kind == 'onset_median'].n_methods.value_counts().sort_index(ascending=False)
cmb = cmb.set_index(['eventid', 'kind']).methods


def km(cl):
    la, lo = SUMMITS[cl]
    c = np.cos(np.radians(la))
    return lambda x, y, z=None: ((np.asarray(x) - lo) * 111.32 * c, -(np.asarray(y) - la) * 110.57)   # y down for SVG


def path(g):
    """SVG path in km (x east, y south) for a (multi)polygon, rings closed with Z."""
    polys = getattr(g, 'geoms', [g])
    out = []
    for p in polys:
        if p.geom_type != 'Polygon' or p.is_empty:
            continue
        for ring in [p.exterior, *p.interiors]:
            xy = np.round(np.asarray(ring.coords)[:-1], 2)
            if len(xy) >= 3:
                out.append('M' + 'L'.join(f'{x:g},{y:g}' for x, y in xy) + 'Z')
    return ''.join(out)


# ---- map layers per cluster, clipped to the events' points + margin ---------------------------
LAYERS, VIEW = {}, {}
for cl, g in P.groupby('cluster'):
    f = km(cl)
    x, y = f(g.lon.values, g.lat.values)
    pad = 4.0
    clip = box(x.min() - pad, y.min() - pad, x.max() + pad, y.max() + pad)
    VIEW[cl] = [round(v, 2) for v in clip.bounds]
    L = {}
    for n, tol, keep in (('huc12', .05, ('huc12', 'name', 'tohuc')), ('huc10', .08, ('name',)), ('glacier', .03, ('GNIS_NAME', 'AREASQKM'))):
        feats = json.load(open(f'{GEO}/{cl}_{n}.geojson'))['features']
        rows, seen = [], set()
        for ft in feats:
            a = ft['properties']
            k = a.get('huc12') or a.get('huc10') or json.dumps(ft['geometry'])[:200]
            if k in seen:                                   # tiles overlap: same feature fetched twice
                continue
            seen.add(k)
            if n == 'glacier' and (a.get('AREASQKM') or 0) < .02:
                continue
            geo = transform(f, shape(ft['geometry'])).buffer(0)
            if not geo.intersects(clip):
                continue
            geo = geo.intersection(clip).simplify(tol)
            d = path(geo)
            if d:
                rows.append({'d': d, **{c: a.get(c) for c in keep}})
        L[n] = rows
    for h in L['huc12']:
        h['name'] = h['name'] or h['huc12']
    L['glacier'] = [{'d': r['d'], 'name': r['GNIS_NAME'] or 'unnamed ice'} for r in L['glacier']]
    LAYERS[cl] = L
    sx, sy = f(SUMMITS[cl][1], SUMMITS[cl][0])
    VIEW[cl] += [float(sx), float(sy)]


def chain(h, to, limit=30):
    c = [h]
    while len(c) < limit and to.get(c[-1]) and to[c[-1]] not in c:
        c.append(to[c[-1]])
    return c


# ---- events --------------------------------------------------------------------------------------
EV = []
evi = ev.set_index('eventid')
for eid, g in P.groupby('eventid'):
    cl = g.cluster.iloc[0]
    f = km(cl)
    to = {h['huc12']: h['tohuc'] for h in LAYERS[cl]['huc12']}
    e = g[g.kind == 'esec'].iloc[0]
    rr = R[R.eventid == eid].set_index('kind')
    ex, ey = f(e.lon, e.lat)
    sx, sy = f(SUMMITS[cl][1], SUMMITS[cl][0])
    pts = []
    for r in g.itertuples():
        x, y = f(r.lon, r.lat)
        q = rr.loc[r.kind] if r.kind in rr.index else None
        pts.append(dict(k=r.kind, x=round(float(x), 2), y=round(float(y), 2), huc=r.huc_name if pd.notna(r.huc_name) else None,
                        h10=r.huc10_name if pd.notna(r.huc10_name) else None, gl=r.glacier if pd.notna(r.glacier) else None,
                        d=None if q is None else round(float(q.dist_km), 2), rel=None if q is None else q.relation,
                        s10=None if q is None else bool(q.same_huc10)))
        if r.kind in CM:
            pts[-1]['ms'] = ' + '.join(MLAB[m] for m in cmb[(eid, r.kind)].split('+'))
    a = evi.loc[eid]
    EV.append(dict(id=int(eid), cl=cl, name=a['name'], type=a['type'], date=str(a.start)[:10], cls=a.subtype if pd.notna(a.subtype) else '',
                   huc=e.huc12 if pd.notna(e.huc12) else None, chain=chain(e.huc12, to)[1:] if pd.notna(e.huc12) else [],
                   rs=round(float(np.hypot(ex - sx, ey - sy)), 1), pts=pts))
EV.sort(key=lambda e: (['rainier', 'sthelens', 'hood', 'baker'].index(e['cl']), e['date']))

# ---- summary numbers -------------------------------------------------------------------------
Rm = R[R.kind.isin(M)].copy()
rs = {e['id']: e['rs'] for e in EV}
Rm['rs'] = Rm.eventid.map(rs)
ct_all = pd.crosstab(Rm.kind, Rm.relation).reindex(index=M, columns=REL).fillna(0).astype(int)
far = Rm[Rm.dist_km > FAR]
ct_far = pd.crosstab(far.kind, far.relation).reindex(index=M, columns=REL).fillna(0).astype(int)
n_far, n_far_other, n_far_down = len(far), int((far.relation == 'other drainage').sum()), int((far.relation == 'downstream').sum())
n_far_same = int((far.relation == 'same').sum())
far_s10 = int(far.same_huc10.sum())
fe = far.groupby('eventid').relation.agg(set)
ev_n, ev_far = Rm.eventid.nunique(), len(fe)
ev_other = int(fe.apply(lambda x: x == {'other drainage'}).sum())
ev_down = int(fe.apply(lambda x: 'downstream' in x).sum())
ev_same = int(fe.apply(lambda x: 'same' in x).sum())
ev_k = far.groupby('eventid').size().value_counts().sort_index()
tt = R[R.kind.isin(['top', 'toe'])]
top_same = (int(((tt.kind == 'top') & (tt.relation == 'same')).sum()), int((tt.kind == 'top').sum()))
toe_same = (int(((tt.kind == 'toe') & (tt.relation == 'same')).sum()), int((tt.kind == 'toe').sum()))
med = Rm.groupby('relation').dist_km.agg(['size', 'median']).reindex(REL)
# summit convergence: share of estimates in the same HUC-12, by distance from ESEC
n_near_summit = sum(e['rs'] <= 3 for e in EV)
conv = []
for lo, hi, lab in ((0, 1, '≤ 1 km'), (1, 2, '1–2 km'), (2, 5, '2–5 km'), (5, 1e9, '> 5 km')):
    z = Rm[(Rm.dist_km > lo) & (Rm.dist_km <= hi)]
    conv.append((lab, len(z), (z.relation == 'same').mean(), z.same_huc10.mean()))
near2 = Rm[Rm.dist_km <= 2]
same2 = (near2.relation == 'same').mean()
n_ev = len(EV)
by_cl = pd.Series([e['cl'] for e in EV]).value_counts()
# each estimate vs the v4 location on the events both have: is it in the ESEC HUC-12 / HUC-10 / glacier?
base = R[R.kind == 'a4'].set_index('eventid')
PAIR = []
for k in ['a3', 'analyst', 'env_onset', 'enveloc', 'amp_max', 'env_peak'] + CM:
    q = R[R.kind == k].set_index('eventid')
    ii = base.index.intersection(q.index)
    b_, q_ = base.loc[ii], q.loc[ii]
    gl = b_.esec_glacier.notna()
    PAIR.append(dict(k=k, n=len(ii), v4=int((b_.relation == 'same').sum()), est=int((q_.relation == 'same').sum()),
                     fixed=[int(i) for i in ii[((b_.relation != 'same') & (q_.relation == 'same')).values]],
                     lost=[int(i) for i in ii[((b_.relation == 'same') & (q_.relation != 'same')).values]],
                     h10_v4=int(b_.same_huc10.sum()), h10=int(q_.same_huc10.sum()), ngl=int(gl.sum()),
                     gl_v4=int(b_.same_glacier[gl].sum()), gl=int(q_.same_glacier[gl].sum()), dkm=float((q_.dist_km - b_.dist_km).median()),
                     valley=[int(i) for i in ii if rs[i] > 3], valley_ok=int(sum(rs[i] > 3 and q.loc[i, 'relation'] == 'same' for i in ii)),
                     valley_v4=int(sum(rs[i] > 3 and base.loc[i, 'relation'] == 'same' for i in ii))))
PAIR = pd.DataFrame(PAIR).set_index('k')
om = PAIR.loc['onset_median']
valley_txt = ('neither v4 nor the median is in the ESEC HUC-12' if om.valley_v4 == om.valley_ok == 0
              else f'v4 is in the ESEC HUC-12 for {om.valley_v4} and the median for {om.valley_ok}')
sum_ok = [i for i in om.valley if (R[(R.kind == 'onset_sum') & (R.eventid == i)].relation == 'same').any()]
def evname(i):
    n = evi.loc[i, 'name'].split(', ')
    return f"{i} {n[0]}" + (f" ({n[1].replace('Mount ', '')})" if len(n) > 1 else '')

# ---- HTML ------------------------------------------------------------------------------------
def cnt(row, far_=False):
    t = int(row.sum())
    return ''.join(f'<td class="r num">{int(row[c]) or "·"}</td>' for c in REL) + f'<td class="r num">{t}</td>'


def glyph(k, s=14):
    """Badge of a combined location (M / Σ / Π); filled in the group colour, outlined for all methods."""
    hol, q = k.startswith('everything'), s / 2 - 1
    fill, ink = ('var(--surface)', 'var(--fg)') if hol else (f'var(--xd-{k})', 'var(--surface)')
    return (f'<svg width="{s}" height="{s}" style="vertical-align:-2px;margin-right:6px" aria-hidden="true"><rect x="1" y="1" width="{2 * q:g}" height="{2 * q:g}" '
            f'rx="{q * .38:.1f}" fill="{fill}" stroke="{ink if hol else "none"}" stroke-width="1.4"/><text x="{s / 2:g}" y="{s / 2:g}" text-anchor="middle" '
            f'dominant-baseline="central" style="fill:{ink};font:700 {q * 1.45:.1f}px var(--f-body)">{BADGE[k.split("_")[1]]}</text></svg>')


sw = lambda k: glyph(k) if k in CM else f'<span class="xl-sw" style="background:var(--xd-{k})"></span>'  # noqa: E731
Rc = R[R.kind.isin(CM)]
ct_c = pd.crosstab(Rc.kind, Rc.relation).reindex(index=CM, columns=REL).fillna(0).astype(int)
far_c = Rc[Rc.dist_km > FAR]
ct_cf = pd.crosstab(far_c.kind, far_c.relation).reindex(index=CM, columns=REL).fillna(0).astype(int)
t_all = ''.join(f'<tr><td>{sw(k)}{LAB[k]}</td>{cnt(ct_all.loc[k])}{cnt(ct_far.loc[k])}</tr>' for k in M)
tot_a, tot_f = ct_all.sum(), ct_far.sum()
t_all += f'<tr class="best"><td><b>all seven methods</b></td>{cnt(tot_a)}{cnt(tot_f)}</tr>'
t_all += '<tr><td colspan="11" class="muted tiny">combined locations (17 Oct item 1)</td></tr>'
t_all += ''.join(f'<tr><td>{sw(k)}{LAB[k]}</td>{cnt(ct_c.loc[k])}{cnt(ct_cf.loc[k])}</tr>' for k in CM)


def prow(k):
    r = PAIR.loc[k]
    gl = f'{r.gl_v4} → {r.gl}' if r.ngl else '·'
    return (f'<tr{" class=best" if k == "onset_median" else ""}><td>{sw(k)}{LAB[k]}</td><td class="r num">{r.n}</td>'
            f'<td class="r num">{r.v4} → <b>{r.est}</b></td><td class="r num">{len(r.fixed) or "·"}</td><td class="r num">{len(r.lost) or "·"}</td>'
            f'<td class="r num">{r.h10_v4} → {r.h10}</td><td class="r num">{gl}<span class="muted"> / {r.ngl}</span></td><td class="r num">{r.dkm:+.1f}</td></tr>')


t_pair = ''.join(prow(k) for k in PAIR.index if k not in CM) + '<tr><td colspan="8" class="muted tiny">combined locations</td></tr>' + ''.join(prow(k) for k in CM)
n_meth_txt = ', '.join(f'{int(v)} events with {k} methods' if i == 0 else f'{int(v)} with {k}' for i, (k, v) in enumerate(n_meth.items()))
t_med = ''.join(f'<tr><td>{r}</td><td class="r num">{int(med.loc[r, "size"]) if pd.notna(med.loc[r, "size"]) else 0}</td><td class="r num">{med.loc[r, "median"]:.1f}</td></tr>' for r in REL if pd.notna(med.loc[r, 'size']))
t_conv = ''.join(f'<tr><td>{lab}</td><td class="r num">{n}</td><td class="r num">{a:.0%}</td><td class="r num">{b:.0%}</td></tr>' for lab, n, a, b in conv)
cl_txt = ', '.join(f'{VOLC[c]} {by_cl[c]}' for c in ['rainier', 'sthelens', 'hood', 'baker'] if c in by_cl)

DATA = dict(L=LAYERS, V=VIEW, E=EV, M=M, C=CM, LAB=LAB, VOLC=VOLC, SETG=SETG)
html = f'''<!-- ===================== 16 OCT: ITEM 5, DRAINAGE ASSOCIATION ===================== -->
<style>
#xdrain{{--xd-a4:var(--v4);--xd-a3:var(--m-late);--xd-analyst:var(--fg);--xd-enveloc:var(--tri);--xd-amp_max:var(--w03);--xd-env_onset:var(--gau);--xd-env_peak:var(--good);
  --xd-c-on:#008aa1;--xd-c-ce:#a8481c;--xd-onset_median:var(--xd-c-on);--xd-onset_sum:var(--xd-c-on);--xd-onset_product:var(--xd-c-on);
  --xd-centroid_median:var(--xd-c-ce);--xd-centroid_sum:var(--xd-c-ce);--xd-centroid_product:var(--xd-c-ce);
  --xd-everything_median:var(--fg);--xd-everything_sum:var(--fg);--xd-everything_product:var(--fg)}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]) #xdrain{{--xd-c-on:#1f9fb3;--xd-c-ce:#d47a45}}}}
:root[data-theme="dark"] #xdrain{{--xd-c-on:#1f9fb3;--xd-c-ce:#d47a45}}
#xd-map{{width:100%;height:auto;display:block;background:var(--sunk);border-radius:6px;touch-action:none}}
#xd-map .h12{{fill:transparent;stroke:none}}
#xd-map .h12o{{fill:none;stroke:var(--muted);stroke-width:1;stroke-opacity:.8;pointer-events:none}}
#xd-map .h12:hover{{fill:var(--accent-soft)}}
#xd-map .h12.ref{{fill:var(--accent);fill-opacity:.22}}
#xd-map .h12o.ref{{stroke:var(--accent);stroke-width:2.5;stroke-opacity:1}}
#xd-map .h12.dn{{fill:var(--accent);fill-opacity:.1}}
#xd-map .h12o.dn{{stroke:var(--accent);stroke-width:1.6;stroke-dasharray:5 3;stroke-opacity:1}}
#xd-map .h10{{fill:none;stroke:var(--muted);stroke-width:2.2;pointer-events:none}}
#xd-map .gl{{fill:#cfe6f5;fill-opacity:.75;stroke:#8fb8d6;stroke-width:.6}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]) #xd-map .gl{{fill:#2b4352;stroke:#56809a}}}}
:root[data-theme="dark"] #xd-map .gl{{fill:#2b4352;stroke:#56809a}}
#xd-map .gl:hover{{fill:#a9d2ee}}
#xd-map text{{font:600 11px var(--f-body);fill:var(--fg);paint-order:stroke;stroke:var(--surface);stroke-width:3px;pointer-events:none}}
.xd-ctl{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.xd-grid{{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,1.25fr);gap:12px;margin-top:8px;align-items:start}}
@media (max-width:820px){{.xd-grid{{grid-template-columns:1fr}}}}
.xd-list{{max-height:560px;overflow:auto;border:1px solid var(--line);border-radius:6px}}
.xd-list table{{font-size:.78rem}}.xd-list td,.xd-list th{{padding:5px 7px}}
.xd-list thead th{{position:sticky;top:0;background:var(--surface)}}
.xd-list tbody tr{{cursor:pointer}}.xd-list tbody tr:hover td{{background:var(--sunk)}}
.xd-list tbody tr.sel td{{background:var(--accent-soft)}}
#xd-tab td,#xd-tab th{{white-space:nowrap}}
#xd-tab tr.sel td{{background:var(--accent-soft)}}
.xd-rel{{font:500 .78rem var(--f-mono);padding:1px 6px;border-radius:4px;background:var(--sunk)}}
.xd-rel.same{{background:var(--good-soft)}}.xd-rel.other{{background:var(--bad-soft)}}.xd-rel.down,.xd-rel.up{{background:var(--warn-soft)}}
</style>
<section id="xdrain">
  <div class="head"><div class="eyebrow">25 · 16 Oct · combined locations 23 Oct</div><h2>Large location errors land in other valleys, not further down the same flow path</h2>
  <p class="muted">Marine (15 Oct) item 5: put the reference and every estimated location on its glacier, drainage and downstream river, and use that with the distance errors to judge which errors matter. Each point (ESEC point, ESEC top and toe, and seven method locations: v3 and v4 picks (section 19) and the five from section 23) is placed in a USGS HUC-12 subwatershed and HUC-10 river basin (Watershed Boundary Dataset) and on the nearest named glacier within 1 km (NHD ice masses). Each HUC-12 records the HUC-12 it drains into, so a method location is <b>same</b> (same HUC-12 as the ESEC point), <b>downstream</b> (on the ESEC point's drainage chain, i.e. along the flow path), <b>upstream</b>, or <b>other drainage</b>. {n_ev} events: {cl_txt}. Since 23 Oct the map and tables also hold the combined locations of Marine's 17 Oct item 1 (companion page <a href="https://claude.ai/artifact/6ByPDQUcPBNFaWPazJXb6v">ESEC location robustness</a>, section 1): the median, sum and product of the onset group and of the envelope peak / centroid group, and of all methods together.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{n_far_other} / {n_far}</div><div class="l">Method locations more than {FAR:.0f} km from ESEC that sit in another drainage. Only {n_far_down} lie downstream on the ESEC flow path, and {n_far_same} in the same HUC-12. Counted per (event, method) location, so one event can count several times.</div></div>
    <div class="key"><div class="v num">{ev_far} / {ev_n}</div><div class="l">Events with at least one method more than {FAR:.0f} km from ESEC. In {ev_other} of them every far location is in another drainage; {ev_down} have one downstream, {ev_same} one in the same HUC-12.</div></div>
    <div class="key"><div class="v num">{med.loc["same", "median"]:.1f} / {med.loc["other drainage", "median"]:.1f}<small>km</small></div><div class="l">Median distance from ESEC of locations in the same HUC-12 / in another drainage.</div></div>
    <div class="key"><div class="v num">{top_same[0]}/{top_same[1]} · {toe_same[0]}/{toe_same[1]}</div><div class="l">ESEC top · toe in the same HUC-12 as the ESEC point: the reference is consistent at this scale.</div></div>
    <div class="key"><div class="v num">{same2:.0%}</div><div class="l">Estimates within 2 km of ESEC that are in the same HUC-12. {n_near_summit} of {len(EV)} ESEC points are within 3 km of the summit, where all drainages meet, so even small errors cross them.</div></div>
  </div>

  <div class="card stage">
    <div class="xd-ctl" role="group" aria-label="Volcano" id="xd-vol"></div>
    <div class="xd-ctl" style="margin-top:8px"><span class="xl-meta">View</span>
      <button class="b" id="xd-mall" aria-pressed="true">All events on this volcano</button>
      <button class="b" id="xd-mone" aria-pressed="false">One event</button>
      <button class="b" id="xd-prev" aria-label="Previous event">◀</button><button class="b" id="xd-next" aria-label="Next event">▶</button>
      <button class="b" id="xd-zoom" aria-pressed="true">Zoom in</button></div>
    <div class="xd-ctl" style="margin-top:8px" id="xd-meth"><span class="xl-meta">Methods</span></div>
    <div class="xd-ctl" style="margin-top:8px" id="xd-comb"><span class="xl-meta">Combined</span></div>
    <div class="xl-read" id="xd-read" aria-live="polite" style="margin-top:8px"></div>
    <div class="xd-grid">
      <svg id="xd-map" viewBox="0 0 960 620" role="img" aria-label="Map of HUC-12 subwatersheds, river basins and glaciers with ESEC and estimated locations"></svg>
      <div class="xd-list"><table id="xd-evt"><thead><tr><th>ESEC</th><th>Date</th><th>Event</th><th class="r">worst km</th></tr></thead><tbody></tbody></table></div>
    </div>
    <div class="legend" id="xd-leg" style="margin-top:6px"></div>
    <p class="muted tiny">Pick a volcano, then either see <b>all its events</b> at once (each method location joined by a line to its own ESEC star; click any star or location, or a row in the list, to open that event) or <b>one event</b>. Method buttons switch methods on and off. Combined locations are badges: <b>M</b> median, <b>Σ</b> sum, <b>Π</b> product; cyan = onset group, rust = envelope peak / centroid group, outlined = all methods (off at first; "all" / "none" switch a whole row). Thin lines: HUC-12 subwatersheds (hover for name); thick grey lines: HUC-10 river basins; blue: glaciers. One-event view: green fill with solid outline = the HUC-12 holding the ESEC point; lighter fill, dashed = the HUC-12s it drains into (its flow path); gold star = ESEC point, ▲ top, ✕ toe of the mapped deposit. "Zoom in" fits the map to the selected event, or in the all-events view to the ESEC stars (switch it off to see far-off locations). "worst km" = largest distance from ESEC among the methods shown.</p>
    <div class="tw" style="margin-top:10px" id="xd-tabw"><table id="xd-tab"><thead><tr><th>Location</th><th class="r">km from ESEC</th><th>HUC-12</th><th>River basin (HUC-10)</th><th>Glacier</th><th>vs ESEC point</th></tr></thead><tbody></tbody></table></div>
  </div>

  <div class="card tw"><h3 style="margin-bottom:8px">Where each method's locations fall, relative to the ESEC point's drainage</h3>
      <table><thead><tr><th rowspan="2">Method</th><th colspan="5" class="r">all locations</th><th colspan="5" class="r">&gt; {FAR:.0f} km from ESEC</th></tr>
      <tr><th class="r">same</th><th class="r">down</th><th class="r">up</th><th class="r">other</th><th class="r">n</th><th class="r">same</th><th class="r">down</th><th class="r">up</th><th class="r">other</th><th class="r">n</th></tr></thead><tbody>{t_all}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">"down" / "up" = on the ESEC HUC-12's drainage chain below / above it. Of the {n_far} far locations, {far_s10} still drain to the same HUC-10 river basin as ESEC. Each row counts events (one location per method per event); the "all seven methods" row adds them up, so it counts (event, method) pairs; the combined rows are not in it. By event: {ev_far} of {ev_n} events have a far location ({", ".join(f"{int(v)} with {k} method{'s' if k > 1 else ''}" for k, v in ev_k.items())} far).</p></div>
  <div class="card tw"><h3 style="margin-bottom:8px">Does combining put the event in the ESEC drainage? Each estimate against the v4 location, on the events both have</h3>
      <p class="muted" style="max-width:78ch;margin-bottom:10px"><b>Median</b>: for one event, take each method's own location as km east and km north, then the median of the east values and, separately, of the north values (a coordinate-wise median; the frame origin does not change it). With two methods it is their midpoint, with four the mean of the middle two on each axis, so one far-off method cannot drag it. Onset group: v4, v3 and analyst picks, envelope onsets and env-loc, as many as located the event ({n_meth_txt}). <b>Sum / product</b>: each method's misfit surface on one 60 × 60 km grid (0.25 km) becomes a likelihood, ln P = −n·m / min(m) (n stations, m misfit); <b>sum</b> = the node where ΣP is largest (good if any method likes it), <b>product</b> = where ΠP is largest (it must suit every method). Peak / centroid group: envelope peaks, envelope centroids and AmpLoc (Rainier only); all methods = both groups. Every combination needs at least two methods.</p>
      <table><thead><tr><th>Estimate</th><th class="r">events</th><th class="r">ESEC HUC-12: v4 → this</th><th class="r">fixed</th><th class="r">lost</th><th class="r">ESEC river basin: v4 → this</th><th class="r">ESEC glacier: v4 → this</th><th class="r">median change in km</th></tr></thead><tbody>{t_pair}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">Counts are events in the same HUC-12 (or HUC-10, or on the same named glacier) as the ESEC point, first for the v4 location, then for the estimate, on the events both located. "fixed" = v4 in another HUC-12 and the estimate in the ESEC one; "lost" = the reverse. Glacier counts only events whose ESEC point is on or within 1 km of a named glacier. "median change" = median over the events of (estimate − v4) distance from ESEC; negative is closer.</p></div>
  <div class="cols">
    <div class="card tw"><h3 style="margin-bottom:8px">Distance by relation</h3>
      <table><thead><tr><th>Relation</th><th class="r">Locations</th><th class="r">Median km</th></tr></thead><tbody>{t_med}</tbody></table>
      </div>
    <div class="card tw"><h3 style="margin-bottom:8px">Drainage crossing grows with the error</h3>
      <table><thead><tr><th>Distance from ESEC</th><th class="r">Locations</th><th class="r">Same HUC-12</th><th class="r">Same river basin</th></tr></thead><tbody>{t_conv}</tbody></table>
      <p class="muted tiny" style="margin-top:8px">{n_near_summit} of {len(EV)} ESEC points lie within 3 km of the summit, so this mostly measures how fast one leaves a summit drainage.</p></div>
  </div>
  <ul class="find">
    <li><span class="pill ok">answer</span><div><b>The onset median puts slightly more events in the ESEC drainage than v4 ({om.est} vs {om.v4} of {om.n}), and the gain is all near the summit.</b> <span class="muted">Same HUC-12 as the ESEC point: {len(om.fixed)} events fixed ({", ".join(evname(i) for i in om.fixed)}), {len(om.lost)} lost ({", ".join(evname(i) for i in om.lost)}). River basin {om.h10_v4} → {om.h10}; glacier {om.gl_v4} → {om.gl} of {om.ngl}. The distance to ESEC {"drops" if om.dkm < 0 else "grows"} by only {abs(om.dkm):.1f} km (median), and {om.n - len(om.valley)} of the {om.n} ESEC points lie within 3 km of the summit, where every HUC-12 meets, so a small shift changes the label. Of the {len(om.valley)} events further down a valley ({", ".join(evname(i) for i in om.valley)}), {valley_txt}; the onset sum is, for {len(sum_ok)} of them ({", ".join(evname(i) for i in sum_ok)}). Over all events, sum and product of the onset surfaces reach the ESEC HUC-12 less often than v4 ({PAIR.loc["onset_sum", "est"]} and {PAIR.loc["onset_product", "est"]}), and the peak / centroid combinations less still ({PAIR.loc["centroid_median", "est"]}–{PAIR.loc["centroid_product", "est"]} of {PAIR.loc["centroid_median", "n"]}). Turn on the badges above and open an event to see them.</span></div></li>
    <li><span class="pill ok">answer</span><div><b>The large errors are not flow-path travel.</b> <span class="muted">If a method located a later, downslope part of a moving flow, its location would sit downstream on the ESEC point's drainage. Of the {n_far} locations more than {FAR:.0f} km off, {n_far_down} do; {n_far_other} are in another drainage, often on the far side of the volcano. So those errors are mislocations (noise picks, emergent onsets, few stations; sections 22–23), not a real source that moved down the valley.</span></div></li>
    <li><span class="pill wip">finding</span><div><b>Tahoma Creek debris flows are not placed down Tahoma Creek.</b> <span class="muted">ESEC 178 and 320 start in Tahoma Creek (Upper Nisqually basin). Their v4 / env-loc / envelope-peak estimates land in the White River and Muddy Fork Cowlitz basins, 6–15 km away on other flanks. The one estimate in the right basin is AmpLoc's for 320 (2.1 km, Kautz Creek, the neighbouring drainage in the same Upper Nisqually basin). Pick Mount Rainier and open them from the list.</span></div></li>
    <li><span class="pill no">caveat</span><div><b>Near the summit a drainage label is not a test.</b> <span class="muted">All HUC-12s of a volcano meet at its summit, and {n_near_summit} of {len(EV)} ESEC points are within 3 km of it. There a 0.5–2 km error already crosses into another HUC-12 (table above), so "other drainage" for a small error says nothing. The relation is informative for the far errors and for events whose source lies well down a valley.</span></div></li>
    <li><span class="pill no">caveat</span><div><b>Map scale.</b> <span class="muted">HUC-12s are 50–150 km² and do not follow every gully; named streams (NHD flowlines) could not be fetched (the USGS service times out on them), so river names come from the HUC-10 / HUC-12 names. Glacier outlines are the NHD ice masses, older than current extents.</span></div></li>
    <li><span class="pill wip">next</span><div><b>Use the drainage as a check, not a metric.</b> <span class="muted">A location in another basin, far from the summit, is a clear flag for a bad location; along the ESEC flow path it may be a moving source. A finer test would use a flow-routing grid from the DEM (steepest-descent path from the ESEC top), instead of HUC polygons.</span></div></li>
  </ul>
  <p class="muted tiny">Sources: <code>scripts/esec_drainage.py</code> (USGS National Map: <code>wbd/MapServer/6</code> HUC-12 with <code>tohuc</code>, <code>wbd/MapServer/5</code> HUC-10, <code>nhd/MapServer/12</code> ice masses; cached in <code>data/reference/geo/</code>), outputs <code>data/esec_loc/drainage/{{points,relations}}.csv</code>; this section <code>docs/dash_src/xdrain_export.py</code>.</p>
</section>
<script>
const XDRAIN={json.dumps(DATA, separators=(',', ':'), ensure_ascii=False)};
addEventListener('DOMContentLoaded',()=>{{
  const svg=document.getElementById('xd-map');if(!svg)return;
  const NS='http://www.w3.org/2000/svg',mk=(t,a,p)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}};
  const X=XDRAIN,read=document.getElementById('xd-read'),tb=document.querySelector('#xd-tab tbody'),lst=document.querySelector('#xd-evt tbody');
  const KS=[...X.M,...X.C],BG={{median:'M',sum:'Σ',product:'Π'}};
  const SH={{a4:'circle',a3:'plus',analyst:'square',enveloc:'diamond',amp_max:'tri',env_onset:'ring',env_peak:'cross'}};
  const RC={{'same':'same','downstream':'down','upstream':'up','other drainage':'other'}};
  const CLS=['rainier','sthelens','hood','baker'].filter(c=>X.E.some(e=>e.cl===c));
  const st={{cl:'rainier',mode:'all',ev:X.E.findIndex(e=>e.id===178),zoom:true,on:new Set([...X.M,...X.C.filter(k=>!k.startsWith('everything'))])}};
  const evs=()=>X.E.map((e,i)=>i).filter(i=>X.E[i].cl===st.cl);
  function badge(g,k,x,y,r){{const q=r*1.15,hol=k.startsWith('everything'),c=`var(--xd-${{k}})`,ink=hol?'var(--fg)':'var(--surface)';
    mk('rect',{{x:x-q,y:y-q,width:2*q,height:2*q,rx:q*.38,fill:hol?'var(--surface)':c,stroke:hol?'var(--fg)':'var(--surface)','stroke-width':hol?1.6:1.5,'vector-effect':'non-scaling-stroke'}},g);
    const t=mk('text',{{x,y:y+q*.04,'text-anchor':'middle','dominant-baseline':'central',style:`fill:${{ink}};stroke:none;font:700 ${{(q*1.45).toFixed(1)}}px var(--f-body);pointer-events:none`}},g);t.textContent=BG[k.split('_')[1]];return t}}
  const glyph=(k,s)=>{{const t=document.createElementNS(NS,'svg');t.setAttribute('width',s);t.setAttribute('height',s);t.style.verticalAlign='middle';mark(t,k,s/2,s/2,s/4);return t.outerHTML}};
  const sw=k=>X.C.includes(k)?glyph(k,20):`<span class="xl-sw" style="background:var(--xd-${{k}})"></span>`;
  function mark(g,k,x,y,r){{if(X.C.includes(k))return badge(g,k,x,y,r);const c=`var(--xd-${{k}})`,s=SH[k],o={{stroke:'var(--surface)','stroke-width':2,'vector-effect':'non-scaling-stroke'}};
    if(s==='circle')return mk('circle',{{cx:x,cy:y,r,fill:c,...o}},g);
    if(s==='ring')return mk('circle',{{cx:x,cy:y,r:r*.9,fill:'var(--surface)',stroke:c,'stroke-width':3,'vector-effect':'non-scaling-stroke'}},g);
    if(s==='square')return mk('rect',{{x:x-r*.85,y:y-r*.85,width:r*1.7,height:r*1.7,fill:c,...o}},g);
    if(s==='diamond')return mk('path',{{d:`M${{x}},${{y-r*1.2}}L${{x+r*1.2}},${{y}}L${{x}},${{y+r*1.2}}L${{x-r*1.2}},${{y}}Z`,fill:c,...o}},g);
    if(s==='tri')return mk('path',{{d:`M${{x}},${{y+r*1.2}}L${{x+r*1.15}},${{y-r*.8}}L${{x-r*1.15}},${{y-r*.8}}Z`,fill:c,...o}},g);
    if(s==='plus'){{const q=r*1.1;return mk('path',{{d:`M${{x-q}},${{y}}L${{x+q}},${{y}}M${{x}},${{y-q}}L${{x}},${{y+q}}`,stroke:c,'stroke-width':3.4,fill:'none','stroke-linecap':'round','vector-effect':'non-scaling-stroke'}},g)}}
    const q=r*.95;return mk('path',{{d:`M${{x-q}},${{y-q}}L${{x+q}},${{y+q}}M${{x-q}},${{y+q}}L${{x+q}},${{y-q}}`,stroke:c,'stroke-width':3.2,fill:'none','stroke-linecap':'round','vector-effect':'non-scaling-stroke'}},g)}}
  function star(x,y,r){{let d='';for(let i=0;i<10;i++){{const a=-Math.PI/2+i*Math.PI/5,rr=i%2?r*.45:r;d+=(i?'L':'M')+(x+rr*Math.cos(a))+','+(y+rr*Math.sin(a))}}return d+'Z'}}
  const hov=(el,html,click)=>{{el.addEventListener('mousemove',ev=>showTip(ev,html));el.addEventListener('mouseleave',hideTip);if(click){{el.style.cursor='pointer';el.addEventListener('click',()=>{{hideTip();click()}})}}}};
  const worst=e=>{{const d=e.pts.filter(p=>st.on.has(p.k)&&p.d!=null).map(p=>p.d);return d.length?Math.max(...d):null}};
  const tipP=(p,e)=>`${{e?`<b>ESEC ${{e.id}}</b> · ${{e.name}}<br>`:''}}<b>${{X.LAB[p.k]}}</b>${{p.d!=null?` · ${{p.d.toFixed(1)}} km from ESEC`:''}}${{p.ms?`<br>of ${{p.ms}}`:''}}<br>${{p.huc||'outside mapped HUC-12s'}}${{p.h10?` · ${{p.h10}} basin`:''}}${{p.gl?`<br>glacier: ${{p.gl}}`:''}}${{p.rel?`<br>vs ESEC: <b>${{p.rel}}</b>${{p.rel!=='same'?(p.s10?' (same river basin)':' (different river basin)'):''}}`:''}}${{e?'<br><i>click to open this event</i>':''}}`;
  function open(i){{st.ev=i;st.mode='one';sync();draw()}}
  function draw(){{svg.innerHTML='';const L=X.L[st.cl],V=X.V[st.cl],one=st.mode==='one',e=one?X.E[st.ev]:null;
    const W=960,Hh=620;let x0,y0,x1,y1;
    if(!st.zoom){{[x0,y0,x1,y1]=V}}else{{const P_=one?e.pts.filter(p=>!KS.includes(p.k)||st.on.has(p.k)):evs().map(i=>X.E[i].pts.find(p=>p.k==='esec')).filter(Boolean),xs=P_.map(p=>p.x),ys=P_.map(p=>p.y);x0=Math.min(...xs);x1=Math.max(...xs);y0=Math.min(...ys);y1=Math.max(...ys);
      const cx=(x0+x1)/2,cy=(y0+y1)/2,h=Math.max(one?5:7,(x1-x0)/2+(one?2:4),((y1-y0)/2+(one?2:4))*W/Hh);x0=cx-h;x1=cx+h;y0=cy-h*Hh/W;y1=cy+h*Hh/W}}
    const s=Math.min(W/(x1-x0),Hh/(y1-y0)),ox=(W-(x1-x0)*s)/2-x0*s,oy=(Hh-(y1-y0)*s)/2-y0*s,P=(x,y)=>[ox+x*s,oy+y*s];
    mk('rect',{{x:0,y:0,width:W,height:Hh,fill:'var(--sunk)'}},svg);
    const g=mk('g',{{transform:`translate(${{ox}},${{oy}}) scale(${{s}})`}},svg);
    const chain=new Set(one?e.chain:[]),ref=one?e.huc:null;
    L.huc12.forEach(h=>{{const p=mk('path',{{d:h.d,class:h.huc12===ref?'h12 ref':chain.has(h.huc12)?'h12 dn':'h12'}},g);hov(p,`<b>${{h.name}}</b><br>HUC-12 ${{h.huc12}}${{h.huc12===ref?'<br>holds the ESEC point':chain.has(h.huc12)?'<br>downstream of the ESEC point':''}}`)}});
    L.glacier.forEach(q=>hov(mk('path',{{d:q.d,class:'gl','vector-effect':'non-scaling-stroke'}},g),`<b>${{q.name}}</b>`));
    L.huc12.forEach(h=>mk('path',{{d:h.d,class:h.huc12===ref?'h12o ref':chain.has(h.huc12)?'h12o dn':'h12o','vector-effect':'non-scaling-stroke'}},g));
    L.huc10.forEach(q=>mk('path',{{d:q.d,class:'h10','vector-effect':'non-scaling-stroke'}},g));
    const top=mk('g',{{}},svg);
    const [sx,sy]=P(V[4],V[5]);mk('path',{{d:`M${{sx}},${{sy-7}}L${{sx+7}},${{sy+5}}L${{sx-7}},${{sy+5}}Z`,fill:'none',stroke:'var(--fg)','stroke-width':1.5}},top);
    mk('text',{{x:sx+9,y:sy+4}},top).textContent='summit';
    const list=one?[st.ev]:evs();
    // lines first, then marks, then ESEC stars on top
    list.forEach(i=>{{const E=X.E[i],es=E.pts.find(p=>p.k==='esec');if(!es)return;const [a,b]=P(es.x,es.y);
      E.pts.filter(p=>st.on.has(p.k)).forEach(p=>{{const [x,y]=P(p.x,p.y);mk('line',{{x1:a,y1:b,x2:x,y2:y,stroke:`var(--xd-${{p.k}})`,'stroke-width':one?1:.9,'stroke-opacity':one?.5:.35}},top)}});
      if(one){{const tp=E.pts.find(p=>p.k==='top'),to=E.pts.find(p=>p.k==='toe');if(tp&&to){{const [c,d]=P(tp.x,tp.y),[u,v]=P(to.x,to.y);mk('line',{{x1:c,y1:d,x2:u,y2:v,stroke:'var(--warn)','stroke-width':2,'stroke-dasharray':'4 3'}},top)}}}}}});
    list.forEach(i=>{{const E=X.E[i];E.pts.filter(p=>st.on.has(p.k)).forEach(p=>{{const [x,y]=P(p.x,p.y);mark(top,p.k,x,y,one?7:5);hov(mk('circle',{{cx:x,cy:y,r:one?13:9,fill:'transparent'}},top),tipP(p,one?null:E),one?null:()=>open(i))}})}});
    if(one)[['toe','✕'],['top','▲']].forEach(([k,ch])=>{{const p=e.pts.find(q=>q.k===k);if(!p)return;const [x,y]=P(p.x,p.y);mk('text',{{x,y:y+5,'text-anchor':'middle',style:'fill:var(--warn);font-size:15px'}},top).textContent=ch;hov(mk('circle',{{cx:x,cy:y,r:11,fill:'transparent'}},top),tipP(p))}});
    list.forEach(i=>{{const E=X.E[i],es=E.pts.find(p=>p.k==='esec');if(!es)return;const [x,y]=P(es.x,es.y);mk('path',{{d:star(x,y,one?11:8),fill:'var(--warn)',stroke:'var(--surface)','stroke-width':1.5}},top);
      hov(mk('circle',{{cx:x,cy:y,r:11,fill:'transparent'}},top),one?tipP(es):`<b>ESEC ${{E.id}}</b> · ${{E.date}}<br>${{E.name}} · ${{E.type}}<br>worst method ${{worst(E)!=null?worst(E).toFixed(1)+' km':'·'}}<br><i>click to open this event</i>`,one?null:()=>open(i))}});
    const kmb=(x1-x0)>30?10:(x1-x0)>12?5:2;mk('line',{{x1:16,y1:Hh-16,x2:16+kmb*s,y2:Hh-16,stroke:'var(--fg)','stroke-width':2.5}},svg);mk('text',{{x:18,y:Hh-24}},svg).textContent=kmb+' km';
    // readout + tables
    if(one){{const es=e.pts.find(p=>p.k==='esec');
      read.innerHTML=`<b>ESEC ${{e.id}}</b> · ${{e.date}} · ${{e.name}} · ${{e.type}}${{e.cls?' ('+e.cls+')':''}} · ESEC point ${{e.rs}} km from the ${{X.VOLC[e.cl]}} summit, in <b>${{es&&es.huc||'?'}}</b>${{es&&es.h10?' ('+es.h10+' basin)':''}}${{es&&es.gl?', '+es.gl:''}}. Flow path: ${{e.chain.length}} HUC-12s downstream shown dashed.`;
      const order=['esec','top','toe',...KS];
      tb.innerHTML=e.pts.filter(p=>!KS.includes(p.k)||st.on.has(p.k)).sort((a,b)=>order.indexOf(a.k)-order.indexOf(b.k)).map(p=>`<tr><td>${{KS.includes(p.k)?sw(p.k):''}}${{X.LAB[p.k]}}${{p.ms?`<br><span class="muted tiny">of ${{p.ms}}</span>`:''}}</td><td class="r num">${{p.d!=null?p.d.toFixed(1):p.k==='esec'?'0':'·'}}</td><td>${{p.huc||'·'}}</td><td>${{p.h10||'·'}}</td><td>${{p.gl||'·'}}</td><td>${{p.rel?`<span class="xd-rel ${{RC[p.rel]}}">${{p.rel}}</span>`:'·'}}</td></tr>`).join('')}}
    else{{const ii=evs(),pts=ii.flatMap(i=>X.E[i].pts.filter(p=>st.on.has(p.k)&&p.d!=null)),far=pts.filter(p=>p.d>5),oth=far.filter(p=>p.rel==='other drainage').length;
      read.innerHTML=`<b>${{X.VOLC[st.cl]}}</b> · ${{ii.length}} events · ${{pts.length}} locations shown, ${{far.length}} more than 5 km from their ESEC point (${{oth}} of them in another drainage). Click a star, a location or a row to open one event.`;
      tb.innerHTML=''}}
    document.getElementById('xd-tabw').hidden=!one;
    lst.querySelectorAll('tr').forEach(r=>r.classList.toggle('sel',one&&+r.dataset.i===st.ev));
  }}
  function sync(){{
    document.querySelectorAll('#xd-vol button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.cl===st.cl));
    document.getElementById('xd-mall').setAttribute('aria-pressed',st.mode==='all');document.getElementById('xd-mone').setAttribute('aria-pressed',st.mode==='one');
    document.getElementById('xd-zoom').setAttribute('aria-pressed',st.zoom);
    lst.innerHTML=evs().map(i=>{{const e=X.E[i],w=worst(e);return `<tr data-i="${{i}}"><td class="num">${{e.id}}</td><td class="num">${{e.date}}</td><td>${{e.name.replace(', '+X.VOLC[e.cl],'')}}<br><span class="muted">${{e.type}}</span></td><td class="r num">${{w!=null?w.toFixed(1):'·'}}</td></tr>`}}).join('');
    lst.querySelectorAll('tr').forEach(r=>r.onclick=()=>open(+r.dataset.i));
  }}
  const vb=document.getElementById('xd-vol');vb.innerHTML='<span class="xl-meta">Volcano</span>'+CLS.map(c=>`<button class="b" data-cl="${{c}}">${{X.VOLC[c]}} (${{X.E.filter(e=>e.cl===c).length}})</button>`).join('');
  vb.querySelectorAll('button').forEach(b=>b.onclick=()=>{{st.cl=b.dataset.cl;if(X.E[st.ev].cl!==st.cl)st.ev=evs()[0];st.mode='all';sync();draw()}});
  function chip(el,k,txt){{const b=document.createElement('button');b.className='chip';b.dataset.k=k;b.setAttribute('aria-pressed',st.on.has(k));b.setAttribute('aria-label',X.LAB[k]);b.innerHTML=`<svg width="16" height="16" style="vertical-align:middle"></svg>${{txt}}`;mark(b.querySelector('svg'),k,8,8,5);
    b.onclick=()=>{{st.on.has(k)?st.on.delete(k):st.on.add(k);b.setAttribute('aria-pressed',st.on.has(k));sync();draw()}};el.appendChild(b)}}
  function allnone(el,ks){{[['all',true],['none',false]].forEach(([t,v])=>{{const b=document.createElement('button');b.className='b';b.textContent=t;
    b.onclick=()=>{{ks.forEach(k=>v?st.on.add(k):st.on.delete(k));el.querySelectorAll('.chip').forEach(c=>c.setAttribute('aria-pressed',st.on.has(c.dataset.k)));sync();draw()}};el.appendChild(b)}})}}
  const mb=document.getElementById('xd-meth');X.M.forEach(k=>chip(mb,k,X.LAB[k]));allnone(mb,X.M);
  const cb=document.getElementById('xd-comb');
  Object.keys(X.SETG).forEach(s=>{{const t=document.createElement('span');t.className='xl-meta';t.textContent=X.SETG[s];cb.appendChild(t);['median','sum','product'].forEach(h=>chip(cb,s+'_'+h,h))}});allnone(cb,X.C);
  document.getElementById('xd-mall').onclick=()=>{{st.mode='all';sync();draw()}};
  document.getElementById('xd-mone').onclick=()=>{{st.mode='one';sync();draw()}};
  document.getElementById('xd-zoom').onclick=()=>{{st.zoom=!st.zoom;sync();draw()}};
  const step=d=>{{const ii=evs(),k=ii.indexOf(st.ev);st.ev=ii[(k<0?0:k+d+ii.length)%ii.length];st.mode='one';sync();draw()}};
  document.getElementById('xd-prev').onclick=()=>step(-1);document.getElementById('xd-next').onclick=()=>step(1);
  document.getElementById('xd-leg').innerHTML=X.M.map(k=>{{const t=document.createElementNS(NS,'svg');t.setAttribute('width',24);t.setAttribute('height',24);t.style.verticalAlign='middle';mark(t,k,12,12,6);return `<span>${{t.outerHTML}}${{X.LAB[k]}}</span>`}}).join('')+Object.keys(X.SETG).map(s=>`<span>${{['median','sum','product'].map(h=>glyph(s+'_'+h,22)).join('')}} ${{X.SETG[s]}}: median · sum · product</span>`).join('')+`<span><svg width="24" height="24" style="vertical-align:middle"><path d="${{star(12,12,9)}}" fill="var(--warn)"/></svg>ESEC point</span>`;
  sync();draw();
}});
</script>
'''
open(f'{H}/xdrain_section.html', 'w').write(html)
print(conv, same2, n_near_summit)
print(PAIR.drop(columns=['valley']).to_string())
print(f'xdrain_section.html {len(html) / 1e6:.2f} MB; {n_ev} events; far {n_far} (other {n_far_other}, down {n_far_down}, same {n_far_same}); '
      f'top {top_same} toe {toe_same}; conv {conv}')
