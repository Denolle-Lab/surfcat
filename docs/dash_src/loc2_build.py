"""Companion page to the SU picker dashboard for the Marine 17 Oct ESEC location items
(the main page is at 14.7 of 16 MB). Same visual identity as template.html.

    python docs/dash_src/loc2_build.py      -> docs/esec_loc2.html
Inputs: data/esec_loc/combine/ (scripts/esec_combine.py), events.csv
"""
import base64
import html
import io
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(REPO, 'data', 'esec_loc')
CMB = os.path.join(D, 'combine')
OUTF = os.path.join(REPO, 'docs', 'esec_loc2.html')
TEMPLATE = os.path.join(REPO, 'docs', 'dash_src', 'template.html')
sys.path.insert(0, os.path.join(REPO, 'scripts'))

ONSET = ['a4', 'a3', 'analyst', 'env_onset', 'enveloc']
CENTROID = ['env_peak', 'env_centroid', 'amp_max']
MLAB = {'a4': 'v4 picks', 'a3': 'v3 picks', 'analyst': 'analyst picks', 'env_onset': 'envelope onsets',
        'enveloc': 'env-loc (XCOR)', 'env_peak': 'envelope peaks', 'env_centroid': 'envelope centroids',
        'amp_max': 'AmpLoc strongest window',
        'sum': 'sum of surfaces', 'product': 'product of surfaces', 'mean': 'mean of locations',
        'median': 'median of locations'}
MCOL = {'a4': '#b0306a', 'a3': '#2f62b8', 'analyst': '#1d2422', 'env_onset': '#2c7a3f', 'enveloc': '#a86a00',
        'env_peak': '#7a3fa6', 'env_centroid': '#c2621b', 'amp_max': '#2f62b8',
        'sum': '#c2621b', 'product': '#7a3fa6', 'mean': '#8b9590', 'median': '#0f6b5c'}
SETLAB = {'onset': 'onset', 'centroid': 'centroid', 'everything': 'all'}
FIG1 = [(177, 'all methods agree'), (333, 'v4 confidently wrong: median rescues, product does not'),
        (296, 'envelope onsets confidently wrong: product follows them'), (176, 'v4 wrong but vague: product rescues')]
FIG2 = [(176, 'centroid group agrees, near ESEC'), (167, 'envelope centroids 39 km off: product ignores it'),
        (128, 'ice fall: every group off by 3-20 km')]


def style_block():
    """<link> + <style> of the main dashboard, so both pages look the same."""
    t = open(TEMPLATE).read()
    head = t[:t.index('</style>') + len('</style>')]
    return head[head.index('<link'):]


def load_lp(eid):
    z = np.load(os.path.join(CMB, 'surfaces', f'{eid}.npz'))
    half, step = float(z['half']), float(z['step'])
    ax_ = np.arange(-half, half + 1e-9, step)
    LP = {}
    for k in z.files:
        if k.startswith('m_'):
            m = k[2:]
            mm = z[k].astype(float)
            a = -float(z[f'n_{m}']) * mm / max(mm.min(), 1e-3)
            LP[m] = a - np.logaddexp.reduce(a)
    return LP, float(z['cx']) + ax_, float(z['cy']) + ax_


def combo(LP, ms, how):
    ms = [m for m in ms if m in LP]
    if len(ms) < 2:
        return None
    if how == 'sum':
        return np.logaddexp.reduce([LP[m] for m in ms], axis=0)
    p = np.sum([LP[m] for m in ms], axis=0)
    return p - np.logaddexp.reduce(p)


def fig_surfaces(events, cols):
    """cols: list of (label, kind, key): kind 'single' -> method key, else key = (set, how)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    loc = pd.read_csv(os.path.join(CMB, 'locations.csv'))
    fig, axs = plt.subplots(len(events), len(cols), figsize=(2.3 * len(cols), 2.6 * len(events)))
    H = 15
    for r, (eid, why) in enumerate(events):
        LP, xs, ys = load_lp(eid)
        n = len(xs)
        Le = loc[loc.eventid == eid]
        for c, (lab, kind, key) in enumerate(cols):
            a = axs[r, c]
            a.set_xticks([]); a.set_yticks([])
            if kind == 'single':
                s = LP.get(key)
                q = Le[(Le.set == 'single') & (Le.how == key)]
                col = MCOL[key]
            else:
                st, how = key
                s = combo(LP, {'onset': ONSET, 'centroid': CENTROID, 'everything': ONSET + CENTROID}[st], how)
                q = Le[(Le.set == st) & (Le.how == how)]
                col = MCOL[how]
            if s is None:
                a.text(0.5, 0.5, 'not located', ha='center', va='center', transform=a.transAxes, color='0.5', fontsize=9)
                a.set_facecolor('#eceeea')
            else:
                p = np.clip((s - s.max()) / 12 + 1, 0, 1).reshape(n, n)
                a.imshow(p, origin='lower', extent=(xs[0], xs[-1], ys[0], ys[-1]), cmap='Greys', vmin=0, vmax=1)
                if len(q):
                    a.plot(q.x, q.y, 'o', ms=8, mfc=col, mec='w', mew=1.2)
                    a.text(0.03, 0.04, f'{q.err_km.iloc[0]:.1f} km', transform=a.transAxes, fontsize=9,
                           color=col, weight='bold', bbox=dict(fc='w', ec='none', alpha=0.8, pad=1.5))
                if kind != 'single':
                    qm = Le[(Le.set == key[0]) & (Le.how == 'median')]
                    if len(qm):
                        a.plot(qm.x, qm.y, 'D', ms=6, mfc=MCOL['median'], mec='w', mew=1)
            a.plot(0, 0, '*', ms=14, color='#e8b400', mec='k', mew=0.7)
            a.set_xlim(-H, H); a.set_ylim(-H, H); a.set_aspect('equal')
            if r == 0:
                a.set_title(lab, fontsize=9.5)
        axs[r, 0].set_ylabel(f'ESEC {eid}\n{why}', fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=80, facecolor='white')
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def cdf_svg(p, keys, labels=None):
    """Empirical CDF of error (km), log x 0.1-40 km, one step line per column of p."""
    labels = labels or {k: MLAB[k] for k in keys}
    W, Hh, l, r, t, b = 760, 300, 46, 200, 12, 36
    lo, hi = np.log10(0.1), np.log10(40)
    X = lambda v: l + (np.log10(np.clip(v, 0.1, 40)) - lo) / (hi - lo) * (W - l - r)  # noqa: E731
    Y = lambda f: t + (1 - f) * (Hh - t - b)  # noqa: E731
    s = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Cumulative share of events by location error" style="width:100%;height:auto;font:11px var(--f-mono)">']
    for v in (0.1, 0.3, 1, 3, 10, 30):
        s.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{t}" y2="{Hh - b}" stroke="var(--line)"/>'
                 f'<text x="{X(v):.1f}" y="{Hh - b + 16}" text-anchor="middle" fill="var(--muted)">{v:g}</text>')
    for f in (0, .25, .5, .75, 1):
        s.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(f):.1f}" y2="{Y(f):.1f}" stroke="var(--line)"/>'
                 f'<text x="{l - 6}" y="{Y(f) + 4:.1f}" text-anchor="end" fill="var(--muted)">{int(f * 100)}%</text>')
    s.append(f'<line x1="{X(3):.1f}" x2="{X(3):.1f}" y1="{t}" y2="{Hh - b}" stroke="var(--muted)" stroke-dasharray="3 3"/>')
    s.append(f'<text x="{(l + W - r) / 2}" y="{Hh - 4}" text-anchor="middle" fill="var(--muted)">km from ESEC location (log)</text>')
    for k, key in enumerate(keys):
        v = np.sort(p[key].dropna().values)
        f = np.arange(1, len(v) + 1) / len(v)
        pts = [f'{X(v[0]):.1f},{Y(0):.1f}']
        for i in range(len(v)):
            pts.append(f'{X(v[i]):.1f},{Y(f[i] - 1 / len(v)):.1f} {X(v[i]):.1f},{Y(f[i]):.1f}')
        pts.append(f'{X(40):.1f},{Y(1):.1f}')
        var = key.split(':')[-1]
        dash = ' stroke-dasharray="5 3"' if key.startswith('centroid') else ''
        w = 2.4 if var in ('median', 'a4') else 1.5
        s.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="var(--c-{var})" stroke-width="{w}"{dash}/>')
        s.append(f'<line x1="{W - r + 14}" x2="{W - r + 34}" y1="{t + 10 + 18 * k}" y2="{t + 10 + 18 * k}" stroke="var(--c-{var})" stroke-width="{w}"{dash}/>'
                 f'<text x="{W - r + 40}" y="{t + 14 + 18 * k}" fill="var(--fg)">{labels[key]}</text>')
    s.append('</svg>')
    return ''.join(s)


DARK = {'a4': '#f07ab0', 'a3': '#7ea6ee', 'analyst': '#e4e9e6', 'env_onset': '#6cc685', 'enveloc': '#e2b04f',
        'env_peak': '#c49ae6', 'env_centroid': '#f0a064', 'amp_max': '#7ea6ee', 'sum': '#f0a064', 'product': '#c49ae6',
        'mean': '#6f7c77', 'median': '#5cc2ad'}
RAMP_L = ['#fbe9e4', '#f3c4b8', '#e8977f', '#d4654a', '#ad3b28', '#7a2216']   # error bands, light: darker = farther
RAMP_D = ['#3a2520', '#5a3128', '#86402f', '#b85a40', '#e0866a', '#f6b9a6']   # dark: brighter = farther
RB = os.path.join(D, 'robust')
SM = os.path.join(D, 'summary')
SLAB = {'a4': 'v4 picks', 'a3': 'v3 picks', 'analyst': 'analyst picks', 'env_onset': 'envelope onsets', 'enveloc': 'env-loc (XCOR)',
        'amp_max': 'AmpLoc strongest window', 'env_peak': 'envelope peaks', 'env_centroid': 'envelope centroids',
        'onset_median': 'median of onset locations (item 1)', 'filtered_a4': 'v4, residual-filtered (item 4)', 'assoc_a4': 'v4 + GaMMA, relocated (main §27)'}
EST_ORDER = ['onset_median', 'analyst', 'amp_max', 'a4', 'filtered_a4', 'assoc_a4', 'a3', 'enveloc', 'env_onset', 'env_centroid', 'env_peak']
BLAB = ['< 1', '1–2', '2–3', '3–5', '5–10', '> 10']
REL = {'same': 'S', 'downstream': 'D', 'upstream': 'U', 'other drainage': 'O', 'no HUC': '?'}


def km_cls(v):
    return ' bad' if v > 5 else ' warn' if v > 3 else ''


def scatter_gap(E):
    """Error (log km) against the azimuthal gap seen from the location, v4 filled, v3 open."""
    W, Hh, l, r, t, b = 760, 320, 52, 20, 14, 40
    lo, hi = np.log10(0.1), np.log10(40)
    X = lambda g: l + g / 360 * (W - l - r)  # noqa: E731
    Y = lambda v: t + (1 - (np.log10(np.clip(v, 0.1, 40)) - lo) / (hi - lo)) * (Hh - t - b)  # noqa: E731
    s = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Location error against azimuthal gap" style="width:100%;height:auto;font:11px var(--f-mono)">']
    for g in range(0, 361, 45):
        s.append(f'<line x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{t}" y2="{Hh - b}" stroke="var(--line)"/>'
                 f'<text x="{X(g):.1f}" y="{Hh - b + 16}" text-anchor="middle" fill="var(--muted)">{g}°</text>')
    for v in (0.1, 0.3, 1, 3, 10, 30):
        s.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--line)"/>'
                 f'<text x="{l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--muted)">{v:g}</text>')
    s.append(f'<line x1="{X(180):.1f}" x2="{X(180):.1f}" y1="{t}" y2="{Hh - b}" stroke="var(--muted)" stroke-dasharray="4 4"/>'
             f'<line x1="{l}" x2="{W - r}" y1="{Y(5):.1f}" y2="{Y(5):.1f}" stroke="var(--muted)" stroke-dasharray="4 4"/>'
             f'<text x="{X(180) + 6:.1f}" y="{t + 12}" fill="var(--muted)">gap 180°</text>'
             f'<text x="{W - r - 4}" y="{Y(5) - 6:.1f}" text-anchor="end" fill="var(--muted)">5 km</text>'
             f'<text x="{(l + W - r) / 2}" y="{Hh - 4}" text-anchor="middle" fill="var(--muted)">azimuthal gap seen from the location</text>'
             f'<text x="14" y="{(t + Hh - b) / 2:.1f}" text-anchor="middle" fill="var(--muted)" transform="rotate(-90 14 {(t + Hh - b) / 2:.1f})">km from ESEC (log)</text>')
    for m, filled in (('a3', False), ('a4', True)):
        for q in E[E.method == m].itertuples():
            fill = f'var(--c-{m})' if filled else 'var(--surface)'
            s.append(f'<circle cx="{X(q.gap):.1f}" cy="{Y(q.err_km):.1f}" r="5" fill="{fill}" stroke="var(--c-{m})" stroke-width="{1.5 if filled else 2}">'
                     f'<title>ESEC {q.eventid} {html.escape(str(q.name))}, {SLAB[m]}: {q.err_km:.1f} km, gap {q.gap:.0f}°, {q.n_sta} stations</title></circle>')
    s.append('</svg>')
    return ''.join(s)


def hist_svg(H):
    """One 100% bar per estimate, split by error band (sequential ramp: darker = farther)."""
    rows = [H.set_index('estimate').loc[e] for e in EST_ORDER if e in set(H.estimate)]
    W, rh, l, r, t = 760, 26, 250, 120, 30
    Hh = t + rh * len(rows) + 10
    s = [f'<svg viewBox="0 0 {W} {Hh}" role="img" aria-label="Share of events by location error band, per estimate" style="width:100%;height:auto;font:11px var(--f-mono)">']
    x0, x1 = l, W - r
    for i, lab in enumerate(BLAB):
        s.append(f'<rect x="{x0 + i * 74}" y="4" width="12" height="12" rx="2" fill="var(--h{i})"/><text x="{x0 + i * 74 + 16}" y="14" fill="var(--muted)">{lab} km</text>')
    for k, q in enumerate(rows):
        y = t + k * rh
        s.append(f'<text x="{l - 8}" y="{y + 15}" text-anchor="end" fill="var(--fg)">{SLAB[q.name]}</text>')
        cum = 0.0
        for i in range(6):
            c = int(q[f'b{i}'])
            w = (x1 - x0) * c / q.n
            if w > 0:
                s.append(f'<rect x="{x0 + (x1 - x0) * cum / q.n:.1f}" y="{y + 3}" width="{max(w - 1.5, 0.5):.1f}" height="{rh - 8}" fill="var(--h{i})">'
                         f'<title>{SLAB[q.name]}: {c} of {int(q.n)} events {BLAB[i]} km</title></rect>')
            cum += c
        s.append(f'<text x="{x1 + 8}" y="{y + 15}" fill="var(--muted)">n {int(q.n)} · {q["median"]:.1f} km</text>')
    s.append('</svg>')
    return ''.join(s)


def robust_parts():
    E = pd.read_csv(os.path.join(RB, 'events.csv'))
    R = pd.read_csv(os.path.join(RB, 'rules.csv'))
    S = pd.read_csv(os.path.join(RB, 'steps.csv')).sort_values(['eventid', 'method', 'step'])
    S['gap_prev'] = S.groupby(['eventid', 'method']).gap.shift()
    S['err_prev'] = S.groupby(['eventid', 'method']).err_km.shift()
    st = S.dropna(subset=['gap_prev'])
    cross = (st.gap > 180) & (st.gap_prev <= 180)
    grow = (st.err_km - st.err_prev) > 1
    a4 = E[E.method == 'a4']
    far4 = a4.err_km > 5
    flags = [('gap above 180°', lambda q: q.gap > 180), ('5 stations or fewer', lambda q: q.n_sta <= 5),
             ('one station moves it > 5 km (leave-one-out)', lambda q: q.loo_max_shift > 5),
             ('bootstrap 90th percentile > 5 km', lambda q: q.boot_90_km > 5)]
    four = list(flags)
    flags.append(('any of the four', lambda q: np.logical_or.reduce([f(q) for _, f in four])))
    frows = ''
    for name, f in flags:
        for m in ('a4', 'a3'):
            q = E[E.method == m]
            fl = np.asarray(f(q), bool)
            far = (q.err_km > 5).values
            frows += (f'<tr><td>{name}</td><td>{SLAB[m]}</td><td class="r num">{int(fl.sum())} / {len(q)}</td>'
                      f'<td class="r num">{int((fl & far).sum())} / {int(far.sum())}</td>'
                      f'<td class="r num">{q.err_km[fl].median():.1f} / {q.err_km[~fl].median():.1f}</td>'
                      f'<td class="r num">{q.err_km[~fl].max():.1f}</td></tr>')
    ftable = ('<div class="tw"><table><thead><tr><th>Flag (no reference needed)</th><th>Picks</th><th class="r">Flagged</th><th class="r">Errors &gt; 5 km caught</th>'
              '<th class="r">Median km, flagged / not</th><th class="r">Largest unflagged km</th></tr></thead><tbody>' + frows + '</tbody></table></div>')
    rrows = ''
    for m in ('a4', 'a3'):
        q0 = E[E.method == m]
        rrows += (f'<tr class="best"><td>{SLAB[m]}: section 19 location</td><td class="r num">{q0.err_km.median():.2f}</td><td class="r num">{int((q0.err_km > 5).sum())}</td>'
                  f'<td class="r num">—</td><td class="r num">0</td></tr>')
        for rule, q in R[R.method == m].groupby('rule', sort=False):
            d = q.err_km - q.base_err
            rrows += (f'<tr><td>{html.escape(rule)}</td><td class="r num">{q.err_km.median():.2f}</td><td class="r num">{int((q.err_km > 5).sum())}</td>'
                      f'<td class="r num">{int((d < -0.5).sum())} / {int((d > 0.5).sum())}</td><td class="r num">{q.removed.mean():.1f}</td></tr>')
        rrows += (f'<tr><td>best step on the path, chosen with ESEC (upper bound)</td><td class="r num">{q0.best_step_err.median():.2f}</td>'
                  f'<td class="r num">{int((q0.best_step_err > 5).sum())}</td><td class="r num">—</td><td class="r num">—</td></tr>')
    rtable = ('<div class="tw"><table><thead><tr><th>Stations removed by residual, until</th><th class="r">Median km</th><th class="r">&gt; 5 km</th>'
              '<th class="r">Better / worse than the full set (&gt; 0.5 km)</th><th class="r">Stations removed (mean)</th></tr></thead><tbody>' + rrows + '</tbody></table></div>')
    g_hi, g_lo = a4[a4.gap > 180], a4[a4.gap <= 180]
    rule_pre = R[(R.method == 'a4') & (R.rule == '|res| > 1.5 s while >= 5 stations and gap <= 180 deg')]
    dpre = rule_pre.err_km - rule_pre.base_err
    h2 = f"""The azimuthal gap, not the choice of stations, decides whether a pick location holds: every v4 error over 5 km has a gap above 180°, and removing stations does not fix it"""
    lede = f"""For every v4 and v3 location of section 19: the stations used and the azimuthal gap seen from the location itself; each station left out in turn; the 200-resample station bootstrap; and the station with the largest residual removed again and again until fewer than 4 consistent picks remain, tracking error, station count and gap at each step."""
    body = f"""  <div class="keys">
    <div class="key"><div class="v num">{int((far4 & (a4.gap > 180)).sum())} / {int(far4.sum())}</div><div class="l">v4 errors over 5 km whose location has a gap above 180° ({len(g_hi)} of {len(a4)} locations have one)</div></div>
    <div class="key"><div class="v num">{g_lo.err_km.median():.1f} <small>vs {g_hi.err_km.median():.1f} km</small></div><div class="l">median v4 error with a gap up to 180° (largest {g_lo.err_km.max():.1f} km) vs above 180°</div></div>
    <div class="key"><div class="v num">{int((dpre < -0.5).sum())} / {int((dpre > 0.5).sum())}</div><div class="l">v4 events better / worse after removing high-residual stations (rule fixed beforehand: |residual| &gt; 1.5 s, ≥ 5 stations, gap ≤ 180°)</div></div>
    <div class="key"><div class="v num">{int((cross & grow).sum())} <small>of {int(cross.sum())}</small></div><div class="l">removals (v4 and v3 paths) that push the gap past 180° and grow the error by more than 1 km (other removals: {int((~cross & grow).sum())} of {int((~cross).sum())})</div></div>
  </div>
  <div class="card"><h3>Error against azimuthal gap</h3><p class="small muted" style="margin:6px 0 4px">One dot per location; filled = v4, open = v3. Hover for the event.</p>{scatter_gap(E)}</div>
  <div class="card"><h3>Which reference-free flag catches the large errors</h3><p class="small muted" style="margin:6px 0 10px">Flags computed from the location alone; "caught" uses ESEC only to score them.</p>{ftable}</div>
  <div class="card"><h3>Removing stations by residual</h3><p class="small muted" style="margin:6px 0 10px">Each rule walks the removal path (worst |residual| first) and stops when the worst residual falls below the cut, or before a step that would leave fewer than 5 stations or a gap above 180°.</p>{rtable}</div>
  <div class="card"><h3>Findings</h3><ul class="f" style="margin-top:10px">
    <li><b>The gap is the flag.</b> All {int(far4.sum())} v4 locations off by more than 5 km have a gap above 180°, so the stations sit on one side of the source and the distance along that side is unconstrained. With a gap up to 180° the largest v4 error is {g_lo.err_km.max():.1f} km. For v3 the gap catches {int(((E.method == 'a3') & (E.err_km > 5) & (E.gap > 180)).sum())} of {int(((E.method == 'a3') & (E.err_km > 5)).sum())}, and the four flags together catch all. The section 26 flag (speed on its 1.5 km/s floor, or one station moving the location more than 5 km) points the same way.</li>
    <li><b>Dropping stations does not help.</b> No residual rule changes the median ({a4.err_km.median():.2f} km for v4) or the count over 5 km by more than one event, and even the best step on each path, chosen with the reference, leaves {int((a4.best_step_err > 5).sum())} v4 errors over 5 km. The large errors are a geometry problem plus a few mistimed picks (section 26), not one bad station to remove.</li>
    <li><b>Removing a station can break the geometry.</b> When a removal pushes the gap past 180°, the error grows by more than 1 km in {int((cross & grow).sum())} of {int(cross.sum())} cases (median {(st[cross].err_km - st[cross].err_prev).median():+.1f} km), against {int((~cross & grow).sum())} of {int((~cross).sum())} other removals. So any station-dropping step should be refused when it would open the gap past 180°.</li>
    <li><b>Leave-one-out and the bootstrap agree with the gap</b> but flag more locations ({int((a4.loo_max_shift > 5).sum())} and {int((a4.boot_90_km > 5).sum())} of {len(a4)} for v4, against {len(g_hi)} for the gap), and cost one relocation per station (leave-one-out) or 200 (bootstrap) per event, where the gap costs none.</li>
    <li><b>What to do with a flagged event:</b> report it with a "one-sided" flag, or locate it with more stations (association over a wider network, main §27) or with the envelope methods, rather than with fewer stations.</li>
    <li><b>Caveat.</b> Flags and rules are judged on the same 49 events the locator was tuned on; the gap is measured from the estimated location, which is itself off when the gap is large.</li>
  </ul></div>
  <p class="tiny muted">Source: surfcat <code>scripts/esec_robust.py</code> → <code>data/esec_loc/robust/</code> (leave-one-out and the location reproduce section 19 exactly).</p>"""
    return dict(h2=h2, lede=lede, body=body)



def robust_section():
    P = robust_parts()
    return f"""
<section id="robust">
  <div class="head"><div class="eyebrow">4 · Station robustness</div>
  <h2>{P["h2"]}</h2>
  <p class="lede">{P["lede"]}</p></div>
{P["body"]}
</section>"""

def summary_parts():
    H = pd.read_csv(os.path.join(SM, 'hist.csv'))
    I = pd.read_csv(os.path.join(SM, 'improve.csv')).set_index('estimate')
    Dg = pd.read_csv(os.path.join(SM, 'drainage.csv')).set_index('estimate')
    DR = pd.read_csv(os.path.join(SM, 'drainage_rows.csv'))
    Er = pd.read_csv(os.path.join(SM, 'errors.csv'))
    ev = pd.read_csv(os.path.join(D, 'events.csv')).set_index('eventid')
    Hs = H.set_index('estimate')
    htable = ('<div class="tw"><table><thead><tr><th>Estimate</th><th class="r">Events</th><th class="r">Median km</th><th class="r">Within 3 km</th><th class="r">&gt; 5 km</th><th class="r">&gt; 10 km</th></tr></thead><tbody>'
              + ''.join(f'<tr{" class=best" if e == "onset_median" else ""}><td>{SLAB[e]}</td><td class="r num">{int(Hs.loc[e, "n"])}</td><td class="r num">{Hs.loc[e, "median"]:.2f}</td>'
                        f'<td class="r num">{Hs.loc[e, "w3"]:.0%}</td><td class="r num">{int(Hs.loc[e, "far5"])}</td><td class="r num">{int(Hs.loc[e, "far10"])}</td></tr>' for e in EST_ORDER if e in Hs.index)
              + '</tbody></table></div>')
    itable = ('<div class="tw"><table><thead><tr><th>Compared with the v4 location</th><th class="r">Events with both</th><th class="r">Better / worse (&gt; 0.5 km)</th>'
              '<th class="r">Median change km</th><th class="r">&gt; 5 km: v4 → this</th></tr></thead><tbody>'
              + ''.join(f'<tr><td>{SLAB[e]}</td><td class="r num">{int(I.loc[e, "n_paired"])}</td><td class="r num">{int(I.loc[e, "better"])} / {int(I.loc[e, "worse"])}</td>'
                        f'<td class="r num">{I.loc[e, "med_change"]:+.2f}</td><td class="r num">{int(I.loc[e, "far5_base"])} → {int(I.loc[e, "far5"])}</td></tr>'
                        for e in ('onset_median', 'assoc_a4', 'filtered_a4', 'enveloc', 'a3'))
              + '</tbody></table></div>')
    dtable = ('<div class="tw"><table><thead><tr><th>Estimate</th><th class="r">Events</th><th class="r">Same HUC-12</th><th class="r">Same river basin (HUC-10)</th>'
              '<th class="r">Up / downstream</th><th class="r">Other drainage</th><th class="r">Same glacier</th></tr></thead><tbody>'
              + ''.join(f'<tr{" class=best" if e == "onset_median" else ""}><td>{SLAB[e]}</td><td class="r num">{int(Dg.loc[e, "n"])}</td><td class="r num">{Dg.loc[e, "same"]:.0%}</td>'
                        f'<td class="r num">{Dg.loc[e, "same_huc10"]:.0%}</td><td class="r num">{Dg.loc[e, "down"]:.0%}</td><td class="r num">{Dg.loc[e, "other"]:.0%}</td>'
                        f'<td class="r num">{Dg.loc[e, "same_glacier"]:.0%} <span class="muted">of {int(Dg.loc[e, "n_glacier"])}</span></td></tr>' for e in EST_ORDER if e in Dg.index)
              + '</tbody></table></div>')
    DR['band'] = pd.cut(DR.dist_km, [0, 1, 2, 3, 5, 1e9], labels=['≤ 1', '1–2', '2–3', '3–5', '> 5'], include_lowest=True)
    bd = DR.groupby('band', observed=True).relation.apply(lambda r: ((r == 'same').mean(), len(r)))
    band_txt = ', '.join(f'{b} km {v[0]:.0%} (n {v[1]})' for b, v in bd.items())
    # per-event: error + drainage relation for the main estimates
    cols = ['a4', 'onset_median', 'assoc_a4', 'filtered_a4', 'amp_max', 'enveloc']
    rel = DR.set_index(['eventid', 'estimate']).relation
    W_ = Er.pivot_table(index='eventid', columns='estimate', values='err_km')
    order = W_['onset_median'].sort_values(na_position='last').index
    prow = []
    for eid in order:
        cells = ''
        for c in cols:
            v = W_.loc[eid, c] if c in W_.columns else np.nan
            if pd.isna(v):
                cells += '<td class="r muted">·</td>'
            else:
                rl = REL.get(rel.get((eid, c), 'no HUC'), '?')
                cells += f'<td class="r num{km_cls(v)}">{v:.1f} <span class="muted">{rl}</span></td>'
        prow.append(f'<tr><td class="num">{eid}</td><td>{html.escape(str(ev.loc[eid, "name"]))} <span class="muted">{html.escape(str(ev.loc[eid, "type"]))}</span></td>{cells}</tr>')
    ptable = ('<div class="tw"><table class="evt"><thead><tr><th>ESEC</th><th>Event</th>' + ''.join(f'<th class="r">{SLAB[c]}</th>' for c in cols)
              + '</tr></thead><tbody>' + ''.join(prow) + '</tbody></table></div>')
    om, asc, flt = Hs.loc['onset_median'], I.loc['assoc_a4'], I.loc['filtered_a4']
    h2 = f"""The median of the onset locations is the best single estimate; association helps a little, station filtering not at all; about half of the locations land in the ESEC point's drainage, because drainages meet at the summits"""
    lede = f"""Every location estimate on the 49 ESEC validation events, side by side: error distribution, how often association or station filtering beats the v4 location, and whether each estimate lands in the ESEC point's drainage and glacier (USGS HUC-12 / HUC-10 watersheds and named glaciers, as in main §25)."""
    body = f"""  <div class="keys">
    <div class="key"><div class="v num">{om['median']:.1f}<small>km</small></div><div class="l">median error of the median of the onset locations, {int(om.n)} events; {int(om.far5)} more than 5 km off (v4 alone: {Hs.loc['a4', 'median']:.1f} km, {int(Hs.loc['a4', 'far5'])} of {int(Hs.loc['a4', 'n'])})</div></div>
    <div class="key"><div class="v num">{int(asc.better)} / {int(asc.worse)}</div><div class="l">events where GaMMA association + relocation beats / loses to the v4 location ({int(asc.n_paired)} events; over 5 km {int(asc.far5_base)} → {int(asc.far5)})</div></div>
    <div class="key"><div class="v num">{int(flt.better)} / {int(flt.worse)}</div><div class="l">the same for residual-based station filtering (item 4): no net effect</div></div>
    <div class="key"><div class="v num">{Dg.loc['onset_median', 'same']:.0%}</div><div class="l">of onset-median locations in the ESEC point's HUC-12 ({Dg.loc['onset_median', 'same_huc10']:.0%} in its river basin, {Dg.loc['onset_median', 'same_glacier']:.0%} on its glacier)</div></div>
  </div>
  <div class="card"><h3>Error distribution of every estimate</h3><p class="small muted" style="margin:6px 0 4px">Share of the events each estimate locates, by distance from the ESEC point; darker = farther. Hover a segment for the count.</p>{hist_svg(H)}</div>
  <div class="card"><h3>The same, in numbers</h3><div style="margin-top:10px">{htable}</div></div>
  <div class="card"><h3>Does association or station filtering help?</h3><div style="margin-top:10px">{itable}</div>
      <p class="small muted" style="margin-top:8px">Association: v4 picks from continuous data grouped by GaMMA (main §27, its chosen setting), relocated with the section 19 locator; it uses only the picks that fit one source. Filtering: item 4's fixed rule.</p></div>
  <div class="card"><h3>Glacier and drainage hit rate</h3><div style="margin-top:10px">{dtable}</div>
      <p class="small muted" style="margin-top:8px">Same glacier counts only events whose ESEC point lies on or within 1 km of a named glacier. Share in the same HUC-12, all estimates pooled, by distance from the ESEC point: {band_txt}.</p></div>
  <div class="card"><h3>Findings</h3><ul class="f" style="margin-top:10px">
    <li><b>Best single estimate: the median of the onset locations</b> ({om['median']:.2f} km, {int(om.far5)} of {int(om.n)} over 5 km, {om['w3']:.0%} within 3 km). Analyst picks ({Hs.loc['analyst', 'median']:.2f} km, 15 events) and AmpLoc ({Hs.loc['amp_max', 'median']:.2f} km, Rainier only) are close; the strongest-radiation methods (envelope peak and centroid) are worst.</li>
    <li><b>Association helps a little.</b> Grouping the continuous picks with GaMMA keeps only picks that fit one source: better than the v4 location in {int(asc.better)} events, worse in {int(asc.worse)}, and {int(asc.far5_base)} → {int(asc.far5)} errors over 5 km on the {int(asc.n_paired)} events it finds. The median barely moves ({asc.med_change:+.2f} km).</li>
    <li><b>Station filtering does not.</b> {int(flt.better)} better, {int(flt.worse)} worse; the large errors come from one-sided station geometry (item 4).</li>
    <li><b>Drainage hits follow the error.</b> Pooled over all estimates, a location in the same HUC-12 as the ESEC point is the rule within 1 km and the exception beyond 5 km ({band_txt.split(', ')[0]} … {band_txt.split(', ')[-1]}). Because the HUC-12s meet at the summits, where most ESEC points lie, even a 1–2 km error often crosses into the next drainage, so "same HUC-12" is a strict test near the summit. Glaciers are small and the hit rate is low for every estimate.</li>
    <li><b>Caveats.</b> The locator was tuned on these events; analyst picks cover 15 events and AmpLoc 24 (Rainier); association covers the {int(asc.n_paired)} events GaMMA found.</li>
  </ul></div>
  <details class="card"><summary><b>Per event: error (km) and drainage</b> <span class="small muted">S = same HUC-12 as the ESEC point, D / U = down- / upstream, O = other drainage; red &gt; 5 km, amber &gt; 3 km; sorted by the onset-median error</span></summary><div style="margin-top:10px">{ptable}</div></details>
  <p class="tiny muted">Source: surfcat <code>scripts/esec_summary.py</code> → <code>data/esec_loc/summary/</code> (drainage from <code>scripts/esec_drainage.py</code>, association from <code>scripts/assoc_eval.py</code>).</p>"""
    return dict(h2=h2, lede=lede, body=body)



def summary_section():
    P = summary_parts()
    return f"""
<section id="summary">
  <div class="head"><div class="eyebrow">5 · Summary over the 49 events</div>
  <h2>{P["h2"]}</h2>
  <p class="lede">{P["lede"]}</p></div>
{P["body"]}
</section>"""

def main():
    import esec_locate as L
    loc = pd.read_csv(os.path.join(CMB, 'locations.csv'))
    md = pd.read_csv(os.path.join(CMB, 'surfaces_meta.csv'))
    ev = pd.read_csv(os.path.join(D, 'events.csv')).set_index('eventid')
    single = loc[loc.set == 'single'].pivot_table(index='eventid', columns='how', values='err_km')
    rng = np.random.default_rng(0)

    def piv(setname):
        return loc[loc.set == setname].pivot_table(index='eventid', columns='how', values='err_km')

    def stats(setname):
        p = piv(setname).join(single[['a4']], how='inner').dropna(subset=['a4'])
        rows = []
        for h in ['a4', 'sum', 'product', 'mean', 'median']:
            dd = (p[h] - p.a4).values
            bs = [np.median(rng.choice(dd, len(dd))) for _ in range(2000)]
            rows.append(dict(how=h, n=len(p), med=p[h].median(), p75=p[h].quantile(.75), w3=(p[h] <= 3).mean(),
                             gt5=int((p[h] > 5).sum()), gt10=int((p[h] > 10).sum()), better=int((dd < -.5).sum()),
                             worse=int((dd > .5).sum()), dmed=np.median(dd), lo=np.percentile(bs, 5), hi=np.percentile(bs, 95)))
        return p, pd.DataFrame(rows).set_index('how')

    def table(s):
        out = ['<div class="tw"><table><thead><tr><th>Estimate</th><th class="r">Median km</th><th class="r">75th pct km</th>'
               '<th class="r">Within 3 km</th><th class="r">&gt; 5 km</th><th class="r">&gt; 10 km</th><th class="r">Better / worse than v4 by &gt; 0.5 km</th>'
               '<th class="r">Median change vs v4 (90% CI)</th></tr></thead><tbody>']
        best = s.drop('a4').sort_values(['gt5', 'med']).index[0]
        for h, r in s.iterrows():
            cls = ' class="best"' if h == best else ''
            ch = '—' if h == 'a4' else f'{r.dmed:+.2f} ({r.lo:+.2f} to {r.hi:+.2f})'
            bw = '—' if h == 'a4' else f'{int(r.better)} / {int(r.worse)}'
            out.append(f'<tr{cls}><td><span class="sw" style="background:var(--c-{h})"></span>{MLAB[h]}</td>'
                       f'<td class="r">{r.med:.2f}</td><td class="r">{r.p75:.2f}</td><td class="r">{r.w3:.0%}</td>'
                       f'<td class="r">{int(r.gt5)}</td><td class="r">{int(r.gt10)}</td><td class="r">{bw}</td><td class="r">{ch}</td></tr>')
        out.append('</tbody></table></div>')
        return ''.join(out)

    p_on, s_on = stats('onset')
    _, s_pk = stats('picks')
    _, s_nv = stats('onset_nov3')
    _, s_ce = stats('centroid')
    _, s_ev = stats('everything')

    # single-method table
    srows = []
    for m in ONSET + CENTROID:
        v = single[m].dropna()
        grp = 'onset' if m in ONSET else 'centroid'
        srows.append(f'<tr><td><span class="sw" style="background:var(--c-{m})"></span>{MLAB[m]}</td><td class="muted">{grp}</td>'
                     f'<td class="r">{len(v)}</td><td class="r">{v.median():.2f}</td><td class="r">{v.quantile(.75):.2f}</td>'
                     f'<td class="r">{(v <= 3).mean():.0%}</td><td class="r">{(v > 5).sum()}</td></tr>')
    single_table = ('<div class="tw"><table><thead><tr><th>Method</th><th>Group</th><th class="r">Events</th><th class="r">Median km</th>'
                    '<th class="r">75th pct km</th><th class="r">Within 3 km</th><th class="r">&gt; 5 km</th></tr></thead><tbody>'
                    + ''.join(srows) + '</tbody></table></div>')

    # onset vs centroid on common events (combined by median and by product)
    G = {}
    for st in ('onset', 'centroid', 'everything'):
        q = loc[loc.set == st]
        for how in ('median', 'product'):
            G[f'{st}:{how}'] = q[q.how == how].set_index('eventid')
    common = G['onset:median'].index.intersection(G['centroid:median'].index)
    cmp = pd.DataFrame({k: v.err_km for k, v in G.items()}).loc[common]
    sep = np.hypot(G['onset:median'].loc[common, 'x'] - G['centroid:median'].loc[common, 'x'],
                   G['onset:median'].loc[common, 'y'] - G['centroid:median'].loc[common, 'y'])
    crow = []
    for k in ['onset:median', 'onset:product', 'centroid:median', 'centroid:product', 'everything:median', 'everything:product']:
        v = cmp[k]
        st, how = k.split(':')
        crow.append(f'<tr><td><span class="sw" style="background:var(--c-{how})"></span>{SETLAB[st]} group, {MLAB[how]}</td>'
                    f'<td class="r">{v.median():.2f}</td><td class="r">{v.quantile(.75):.2f}</td><td class="r">{(v <= 3).mean():.0%}</td>'
                    f'<td class="r">{(v > 5).sum()}</td><td class="r">{(v > 10).sum()}</td></tr>')
    cmp_table = ('<div class="tw"><table><thead><tr><th>Combined location</th><th class="r">Median km</th><th class="r">75th pct km</th>'
                 '<th class="r">Within 3 km</th><th class="r">&gt; 5 km</th><th class="r">&gt; 10 km</th></tr></thead><tbody>'
                 + ''.join(crow) + '</tbody></table></div>')

    # along the runout: is the centroid location further down the path than the onset location?
    rr = []
    for st in ('onset', 'centroid'):
        for eid, r in G[f'{st}:median'].iterrows():
            e = ev.loc[eid]
            if pd.isna(e.topLat) or pd.isna(e.toeLat):
                continue
            tx, ty = L.km_xy(e.topLat, e.topLon, e.latitude, e.longitude)
            ox, oy = L.km_xy(e.toeLat, e.toeLon, e.latitude, e.longitude)
            ln = np.hypot(ox - tx, oy - ty)
            if ln < 1:
                continue
            rr.append(dict(eventid=eid, set=st, frac=((r.x - tx) * (ox - tx) + (r.y - ty) * (oy - ty)) / ln ** 2,
                           toe_closer=np.hypot(r.x - ox, r.y - oy) < np.hypot(r.x - tx, r.y - ty)))
    rr = pd.DataFrame(rr)
    rp = rr.pivot(index='eventid', columns='set', values='frac').dropna()
    toe_share = rr.groupby('set').toe_closer.mean()

    # per-event table
    cols_e = ['a4', 'a3', 'analyst', 'env_onset', 'enveloc', 'env_peak', 'env_centroid', 'amp_max']
    tab = single[cols_e].copy()
    for st in ('onset', 'centroid', 'everything'):
        tab[f'{st}:median'] = piv(st)['median']
    tab = tab.dropna(subset=['onset:median', 'centroid:median'], how='all').sort_values('onset:median', ascending=False)
    hdr = cols_e + ['onset:median', 'centroid:median', 'everything:median']
    hl = {**MLAB, 'onset:median': 'onset median', 'centroid:median': 'centroid median', 'everything:median': 'all median'}
    rows = []
    for eid, r in tab.iterrows():
        e = ev.loc[eid]
        cells = []
        for k in hdr:
            v = r.get(k, np.nan)
            sep_ = ' sepl' if k == 'onset:median' else ''
            if pd.isna(v):
                cells.append(f'<td class="r muted{sep_}">·</td>')
            else:
                c = 'bad' if v > 5 else ('warn' if v > 3 else '')
                cells.append(f'<td class="r {c}{sep_}">{v:.1f}</td>')
        rows.append(f'<tr><td class="mono">{eid}</td><td>{html.escape(str(e["name"]))}<div class="tiny muted">{html.escape(str(e["type"]))}</div></td>'
                    + ''.join(cells) + '</tr>')
    ev_table = ('<div class="tw"><table class="evt"><thead><tr><th>ESEC</th><th>Event</th>'
                + ''.join(f'<th class="r{" sepl" if k == "onset:median" else ""}">{hl[k]}</th>' for k in hdr)
                + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')

    mm = md.groupby('method').grid_vs_own_km.median()
    flat = md[md.grid_vs_own_km > 1]
    toks_l = ';'.join(f'--c-{k}:{v}' for k, v in MCOL.items()) + ';' + ';'.join(f'--h{i}:{c}' for i, c in enumerate(RAMP_L))
    toks_d = ';'.join(f'--c-{k}:{v}' for k, v in DARK.items()) + ';' + ';'.join(f'--h{i}:{c}' for i, c in enumerate(RAMP_D))
    css = f"""
<style>
:root{{{toks_l}}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{{toks_d}}}}}
:root[data-theme="dark"]{{{toks_d}}}
.wrap{{padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:7px;vertical-align:-1px}}
td.bad{{color:var(--bad);font-weight:600}} td.warn{{color:var(--warn)}}
table.evt td,table.evt th{{padding:5px 7px;font-size:.8rem}}
.sepl{{border-left:2px solid var(--line)}}
.figwrap{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px;overflow-x:auto}}
.figwrap img{{display:block;min-width:760px;width:100%}}
ul.f{{margin:0;padding-left:1.2em;display:flex;flex-direction:column;gap:8px;max-width:78ch}}
</style>"""
    status = [('1', 'Combine onset-based locations: surfaces vs averaging', 'ok', 'done'),
              ('2', 'Group by measurement type: onset vs centroid', 'ok', 'done'),
              ('3', 'Association on continuous data vs catalog', 'ok', 'done, main §27'),
              ('4', 'Station robustness: leave-one-out, residual removal, azimuthal gap', 'ok', 'done'),
              ('5', '49-event summary: error histograms, glacier / drainage hit rate', 'ok', 'done')]
    strip = ''.join(f'<div class="step"><b>{n} · {html.escape(t)}</b><span class="pill {c}">{s}</span></div>' for n, t, c, s in status)

    f1 = fig_surfaces(FIG1, [(MLAB[m], 'single', m) for m in ONSET] + [('onset sum', 'set', ('onset', 'sum')),
                                                                      ('onset product', 'set', ('onset', 'product'))])
    f2 = fig_surfaces(FIG2, [(MLAB[m], 'single', m) for m in CENTROID] + [('centroid product', 'set', ('centroid', 'product')),
                                                                         ('onset product', 'set', ('onset', 'product')),
                                                                         ('all-methods product', 'set', ('everything', 'product'))])
    n_on = int(s_on.loc['a4', 'n'])
    body = f"""<title>ESEC Location Robustness</title>
<meta name="claude:viewport-fit-sides" content="cover">
{style_block()}
{css}
<div class="wrap">
<header class="head">
  <div class="eyebrow">SU picker · ESEC location · companion page</div>
  <h1>ESEC location robustness</h1>
  <p class="lede">Action items from the 17 Oct meeting with Marine. Same 49 ESEC validation events as sections 19–27 of the main dashboard; reference = ESEC catalog location.</p>
</header>
<section>
  <div class="head"><div class="eyebrow">Status</div><h2>Five items</h2></div>
  <div class="strip">{strip}</div>
</section>

<section id="combine">
  <div class="head"><div class="eyebrow">1 · Combine onset-based locations</div>
  <h2>The median of the onset locations beats every surface combination</h2>
  <p class="lede">Each onset method's misfit surface was rebuilt on one shared grid, and the surfaces were summed or multiplied. The result was compared with averaging the locations the methods had already picked. {n_on} events have a v4 location and at least one other onset location.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{s_on.loc['median', 'gt5']} <small>vs {s_on.loc['a4', 'gt5']}</small></div><div class="l">events more than 5 km off: median of onset locations vs v4 alone ({n_on} events)</div></div>
    <div class="key"><div class="v num">{s_on.loc['median', 'gt10']} <small>vs {s_on.loc['a4', 'gt10']}</small></div><div class="l">events more than 10 km off, same comparison</div></div>
    <div class="key"><div class="v num">{s_on.loc['median', 'better']} / {s_on.loc['median', 'worse']}</div><div class="l">events where the median is better / worse than v4 by more than 0.5 km</div></div>
    <div class="key"><div class="v num">{s_on.loc['median', 'med']:.2f}<small>km</small></div><div class="l">median error of the median location (v4 alone {s_on.loc['a4', 'med']:.2f} km)</div></div>
  </div>

  <div class="card"><h3>How the surfaces are built and combined</h3>
  <ul class="f small" style="margin-top:10px">
    <li><b>Onset methods.</b> v4 picks, v3 picks, analyst picks (15 events), envelope onsets and env-loc. For the pick and envelope methods, the stations each final location used (after the outlier loop of section 19). env-loc's XCOR lags track onset differences (section 23), so it counts as onset.</li>
    <li><b>Shared grid.</b> 60 × 60 km at 0.25 km, centred on the median position of every station any method used (no use of the ESEC location), nodes on the DEM surface. Time misfit = mean |residual| in s, origin time = median residual, minimised over apparent velocity 1.5–3.5 km/s, the same locator as section 19. env-loc: XCOR's own misfit (minimum over depth) on its 0.04° grid (about 4.4 × 3 km), interpolated onto the shared grid; re-running XCOR reproduces all 40 stored env-loc locations exactly.</li>
    <li><b>Check.</b> Each method's grid minimum lands on its stored location (median offset {mm.max():.2f} km or less per method). The {len(flat)} method-events off by more than 1 km have flat or two-lobed surfaces, with a 90% area of tens to hundreds of km².</li>
    <li><b>Surface to probability.</b> ln P = −n · m / m<sub>min</sub>, n stations, m<sub>min</sub> the best-node misfit, normalised over the grid. For an L1 time misfit this is the Laplace likelihood; XCOR and AmpLoc misfits get the same relative form.</li>
    <li><b>Sum</b> = argmax Σ P<sub>i</sub>: a node is good if any method likes it. <b>Product</b> = argmax Π P<sub>i</sub>: a node must suit every method. <b>Mean / median</b> = of the methods' own locations, no surfaces.</li>
  </ul></div>

  <div class="card"><h3>Every onset method the event has</h3><p class="small muted" style="margin:6px 0 10px">{n_on} events, 2–5 onset methods each. Highlighted = fewest events off by more than 5 km.</p>{table(s_on)}</div>
  <div class="cols">
    <div class="card"><h3>Without v3</h3><p class="small muted" style="margin:6px 0 10px">v3 and v4 share training data and usually the same stations. Dropping v3 ({int(s_nv.loc['a4', 'n'])} events) leaves one model vote.</p>
      <p class="small">Median of locations: {s_nv.loc['median', 'med']:.2f} km, {s_nv.loc['median', 'gt5']} events &gt; 5 km (v4 {s_nv.loc['a4', 'gt5']}), better / worse {s_nv.loc['median', 'better']} / {s_nv.loc['median', 'worse']}. Product: {s_nv.loc['product', 'med']:.2f} km, {s_nv.loc['product', 'gt5']} &gt; 5 km. The median still helps but less: v3 often gives the right answer when v4 does not (ESEC 333: 2.7 vs 26.6 km), so its extra vote earns its place.</p></div>
    <div class="card"><h3>v4 + envelope onsets only</h3><p class="small muted" style="margin:6px 0 10px">{int(s_pk.loc['a4', 'n'])} events. With two methods, the mean and median are the same midpoint.</p>
      <p class="small">Product {s_pk.loc['product', 'med']:.2f} km, better / worse than v4 {s_pk.loc['product', 'better']} / {s_pk.loc['product', 'worse']}; midpoint {s_pk.loc['median', 'med']:.2f} km, {s_pk.loc['median', 'better']} / {s_pk.loc['median', 'worse']}. Envelope onsets alone are less accurate than v4, so with two votes they mostly pull v4 off.</p></div>
  </div>

  <div class="card"><h3>Error distribution, onset combinations</h3><p class="small muted" style="margin:6px 0 4px">Share of the {n_on} events located within a given distance of ESEC. Dashed line = 3 km.</p>{cdf_svg(p_on, ['a4', 'sum', 'product', 'median'])}</div>

  <div class="card"><h3>Four example events</h3><p class="small muted" style="margin:6px 0 10px">Probability surface of each onset method and of the two combinations, ±15 km around ESEC (gold star); dark = likely (ln P, darkest = best node, white = 12 or more log units below it). Dot = that column's location and its error; green diamond on the combination panels = median of locations.</p>
  <div class="figwrap"><img alt="Onset probability surfaces for ESEC events 177, 333, 296 and 176" src="{f1}"></div></div>

  <div class="card"><h3>Findings</h3><ul class="f" style="margin-top:10px">
    <li><b>The median of the onset locations is the robust choice.</b> It cuts events off by more than 5 km from {s_on.loc['a4', 'gt5']} to {s_on.loc['median', 'gt5']} and more than 10 km from {s_on.loc['a4', 'gt10']} to {s_on.loc['median', 'gt10']}, and it is better than v4 by more than 0.5 km in {s_on.loc['median', 'better']} events and worse in {s_on.loc['median', 'worse']}. The typical event barely moves (median change {s_on.loc['median', 'dmed']:+.2f} km), so the gain is all in the tail. Adding env-loc as a fifth vote improved it further (round 1 without env-loc: 5 events &gt; 5 km).</li>
    <li><b>The product follows the sharpest surface, right or wrong.</b> Each surface is scaled by its own best-node misfit, so a method with many stations and a tight fit dominates. ESEC 333: v4 is confidently wrong at 27 km and the product lands 17 km off, while the median is 1 km off. ESEC 296: the envelope onsets are confidently wrong and the product follows them to 32 km. Weighting by √n or equally did not change this in round 1.</li>
    <li><b>The sum removes the worst cases but blurs good ones.</b> No event is more than 10 km off, but the median error rises to {s_on.loc['sum', 'med']:.2f} km: when two methods disagree, the sum picks whichever lobe is broader.</li>
    <li><b>Caveats.</b> The locator was tuned on these 49 events (section 19), so the absolute numbers are optimistic; the comparison between combinations is fair. Analyst picks cover only 15 events.</li>
  </ul></div>
</section>

<section id="groups">
  <div class="head"><div class="eyebrow">2 · Onset vs centroid</div>
  <h2>Onset methods find the ESEC location; centroid methods scatter, and not downslope</h2>
  <p class="lede">The same combinations for the methods that measure where the signal is strongest (envelope peak, envelope energy centroid, AmpLoc's strongest window), then compared with the onset group on the {len(common)} events both groups locate.</p></div>
  <div class="keys">
    <div class="key"><div class="v num">{cmp['onset:median'].median():.2f}<small>km</small></div><div class="l">onset group, median of locations ({len(common)} common events)</div></div>
    <div class="key"><div class="v num">{cmp['centroid:median'].median():.2f}<small>km</small></div><div class="l">centroid group, median of locations, same events</div></div>
    <div class="key"><div class="v num">{sep.median():.1f}<small>km</small></div><div class="l">median distance between the onset and centroid combined locations</div></div>
    <div class="key"><div class="v num">{toe_share['centroid']:.0%}</div><div class="l">of runout events (≥ 1 km top to toe) where the centroid location is closer to the toe than the top (onset {toe_share['onset']:.0%})</div></div>
  </div>
  <div class="card"><h3>Each method alone</h3><p class="small muted" style="margin:6px 0 10px">Error vs ESEC on the events each method locates. AmpLoc runs only on Rainier events.</p>{single_table}</div>
  <div class="card"><h3>Combined by group, {len(common)} common events</h3><p class="small muted" style="margin:6px 0 10px">"All" = onset + centroid methods together.</p>{cmp_table}</div>
  <div class="card"><h3>Error distribution by group</h3><p class="small muted" style="margin:6px 0 4px">{len(common)} common events; dashed lines = centroid group.</p>{cdf_svg(cmp, ['onset:median', 'onset:product', 'centroid:median', 'centroid:product'], {'onset:median': 'onset, median', 'onset:product': 'onset, product', 'centroid:median': 'centroid, median', 'centroid:product': 'centroid, product'})}</div>
  <div class="card"><h3>Centroid-group combinations vs v4</h3><p class="small muted" style="margin:6px 0 10px">{int(s_ce.loc['a4', 'n'])} events with a v4 location and two or more centroid locations.</p>{table(s_ce)}</div>
  <div class="card"><h3>All methods together vs v4</h3><p class="small muted" style="margin:6px 0 10px">{int(s_ev.loc['a4', 'n'])} events, onset and centroid surfaces in one combination.</p>{table(s_ev)}</div>
  <div class="card"><h3>Three example events</h3><p class="small muted" style="margin:6px 0 10px">Centroid surfaces, then the product of each group and of all methods. Same scale and markers as above.</p>
  <div class="figwrap"><img alt="Centroid probability surfaces and group products for ESEC events 176, 167 and 128" src="{f2}"></div></div>
  <div class="card"><h3>Findings</h3><ul class="f" style="margin-top:10px">
    <li><b>Onset beats centroid as a group.</b> On the same {len(common)} events: median {cmp['onset:median'].median():.2f} vs {cmp['centroid:median'].median():.2f} km, within 3 km {(cmp['onset:median'] <= 3).mean():.0%} vs {(cmp['centroid:median'] <= 3).mean():.0%}, more than 5 km off {(cmp['onset:median'] > 5).sum()} vs {(cmp['centroid:median'] > 5).sum()}. Of the centroid methods only AmpLoc is close to the onset methods (median {single['amp_max'].median():.2f} km); envelope peaks and centroids are {single['env_centroid'].median():.1f}–{single['env_peak'].median():.1f} km off.</li>
    <li><b>The two groups point to different places</b>, a median {sep.median():.1f} km apart (75th percentile {sep.quantile(.75):.1f} km), consistent with section 23.</li>
    <li><b>The centroid offset is not the flow moving downhill.</b> If the strongest radiation came from the moving mass, centroid locations would sit further along the top-to-toe line than onset locations. They do not: on {len(rp)} runout events, the centroid location is further downslope than the onset location in only {(rp.centroid > rp.onset).mean():.0%}, and it is closer to the top than the toe in {1 - toe_share['centroid']:.0%}. The centroid scatter looks like noise from emergent, long-duration envelopes, which matches section 25 (far locations land in other drainages, not downstream).</li>
    <li><b>Mixing groups helps a little, for the wrong reason.</b> The all-methods product has median {s_ev.loc['product', 'med']:.2f} km and the all-methods median has {s_ev.loc['median', 'gt10']} events more than 10 km off. But the extra votes are centroid locations of a different physical point; they help mostly as independent noise that breaks ties between disagreeing onset methods. The cleaner recommendation stays: median of the onset locations, with the centroid group kept separate as a second estimate.</li>
  </ul></div>

  <details class="card"><summary><b>Per-event errors (km)</b> <span class="small muted">sorted by onset-median error; red &gt; 5 km, amber &gt; 3 km</span></summary><div style="margin-top:10px">{ev_table}</div></details>
  <p class="tiny muted">Source: surfcat <code>scripts/esec_combine.py</code> and <code>scripts/esec_xcor_surface.py</code> → <code>data/esec_loc/combine/</code>; page built by <code>docs/dash_src/loc2_build.py</code>.</p>
</section>
{robust_section()}
{summary_section()}
</div>"""
    open(OUTF, 'w').write(body)
    print(OUTF, f'{os.path.getsize(OUTF) / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
