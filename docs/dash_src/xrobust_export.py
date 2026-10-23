"""Dashboard section #xrobust (23 Oct): Marine's 17 Oct items 4 and 5 on the main page. The content
is the companion page's sections 4 and 5 (loc2_build.robust_parts / summary_parts, from
scripts/esec_robust.py and scripts/esec_summary.py) under one heading, with "main §" references
turned into this page's section numbers. Writes xrobust_section.html for build.py (__XROBUST__).

    ~/miniconda3/envs/surface/bin/python docs/dash_src/xrobust_export.py
"""
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import loc2_build as LB  # noqa: E402

R, S = LB.robust_parts(), LB.summary_parts()
here = lambda t: t.replace('main §', 'section ')  # noqa: E731
tok = lambda c, ramp: ';'.join([f'--c-a4:{c["a4"]}', f'--c-a3:{c["a3"]}'] + [f'--h{i}:{x}' for i, x in enumerate(ramp)])  # noqa: E731
light, dark = tok(LB.MCOL, LB.RAMP_L), tok(LB.DARK, LB.RAMP_D)

html = f'''<!-- ===================== 23 OCT: STATION ROBUSTNESS + 49-EVENT SUMMARY (Marine 17 Oct items 4-5) ===================== -->
<style>
:root{{{light}}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{{dark}}}}}
:root[data-theme="dark"]{{{dark}}}
#xrobust ul.f{{margin:0;padding-left:1.2em;display:flex;flex-direction:column;gap:8px;max-width:78ch}}
#xrobust td.bad{{color:var(--bad);font-weight:600}} #xrobust td.warn{{color:var(--warn)}}
#xrobust table.evt td,#xrobust table.evt th{{padding:5px 7px;font-size:.8rem}}
#xrobust .xr-part{{display:flex;flex-direction:column;gap:10px;border-top:1px solid var(--line);padding-top:16px}}
#xrobust .xr-part h3{{font:600 1.2rem/1.3 var(--f-display)}}
</style>
<section id="xrobust">
  <div class="head"><div class="eyebrow">29 · Latest · 23 Oct</div><h2>Station geometry, not the choice of stations, sets the large pick-location errors; over the 49 events the median of the onset locations is the best estimate</h2>
  <p class="muted">Marine's 17 Oct items 4 and 5, also on the companion page <a href="https://claude.ai/artifact/6ByPDQUcPBNFaWPazJXb6v">ESEC location robustness</a> (sections 4–5 there). Item 4 asks how much the v4 / v3 locations of section 19 depend on the stations used; item 5 puts every location estimate of sections 19–28 side by side on the 49 ESEC validation events.</p></div>
  <div class="xr-part"><div class="eyebrow">Item 4 · Station robustness</div><h3>{here(R["h2"])}</h3><p class="muted">{here(R["lede"])}</p></div>
{here(R["body"])}
  <div class="xr-part"><div class="eyebrow">Item 5 · Summary over the 49 events</div><h3>{here(S["h2"])}</h3><p class="muted">{here(S["lede"])}</p></div>
{here(S["body"])}
</section>
'''
open(f'{H}/xrobust_section.html', 'w').write(html)
print(f'xrobust_section.html {len(html) / 1e6:.2f} MB')
