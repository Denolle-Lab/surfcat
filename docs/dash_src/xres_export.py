"""Dashboard section #xres (14 Oct): sweep of the pick locator's residual cutoff (MAX_RES: drop a
pick more than this many s off the fit; also the association window). Reads
data/esec_loc/maxres_sweep/locations_maxres<r>.csv (scripts/esec_locate.py locate --max-res r
--variants 3d_assoc --boot 0 --suffix _maxres<r>) -> xres.json for build.py (__XRES__)."""
import json
import os

import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser('~/surfcat/data/esec_loc/maxres_sweep')
R = [3, 2, 1, 0.5, 0.25]
L = {r: pd.read_csv(f'{D}/locations_maxres{r:g}.csv') for r in R}
rows, paired, cdf = [], {}, {}
for m in ('a4', 'a3', 'analyst'):
    ids = set.intersection(*[set(L[r][L[r].method == m].eventid) for r in R])
    paired[m] = dict(n=len(ids), med=[], p75=[])
    cdf[m] = {}
    for r in R:
        d = L[r][L[r].method == m]
        p = d[d.eventid.isin(ids)].err_km
        paired[m]['med'].append(round(float(p.median()), 2))
        paired[m]['p75'].append(round(float(p.quantile(.75)), 2))
        cdf[m][f'{r:g}'] = sorted(round(float(v), 2) for v in d.err_km)
        rows.append(dict(m=m, r=r, n=len(d), med=round(float(d.err_km.median()), 2), p75=round(float(d.err_km.quantile(.75)), 2),
                         w3=round(float((d.err_km <= 3).mean()), 3), nsta=float(d.n_sta.median()), mis=round(float(d.misfit_s.median()), 2),
                         vb=round(float(((d.v_kms <= 1.51) | (d.v_kms >= 3.49)).mean()), 2)))
a = L[3][L[3].method == 'a4'].set_index('eventid').err_km
lost = {f'{r:g}': [int(len(a.index.difference(L[r][L[r].method == 'a4'].eventid))),
                   round(float(a[a.index.difference(L[r][L[r].method == 'a4'].eventid)].median()), 2) if r != 3 else None] for r in R}
json.dump(dict(R=R, rows=rows, paired=paired, cdf=cdf, lost=lost), open(f'{H}/xres.json', 'w'), separators=(',', ':'))
print(json.dumps(dict(paired=paired, lost=lost)))
