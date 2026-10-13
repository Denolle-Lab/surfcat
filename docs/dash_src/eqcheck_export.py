"""Data for dashboard section #eqcheck (9 Oct): eq-like miss check + cleaned retrain -> eqcheck.json."""
import json, os
import numpy as np, pandas as pd
from obspy.geodetics import gps2dist_azimuth

R = os.path.expanduser('~/surfcat')
H = os.path.dirname(os.path.abspath(__file__))
t = pd.read_csv(f'{R}/data/qc/eqlike_check/traces.csv')
c = pd.read_csv(f'{R}/data/qc/eqlike_check/quakexnet_control.csv')
ev = pd.read_csv(f'{R}/data/qc/su_event_distance.csv')
ex = pd.read_csv(f'{R}/splits/su_picker_v1_exclude_far.csv')
O = {}
lab = ['eq', 'px', 'no', 'su']
O['traces'] = [dict(orid=int(r.source_id), sta=r.station, ch=r.channel, nc=int(r.n_comp), tgt=bool(r.is_target), t=float(r.t),
                    q={l: round(float(getattr(r, f'qxn_esec_exp_{l}')), 3) for l in lab},
                    qb={l: round(float(getattr(r, f'qxn_base_{l}')), 3) for l in lab},
                    rise=round(float(r.rise_s), 2), coda=round(float(r.coda_s), 1), c0=round(float(r.cent_0_3s), 1),
                    c1=round(float(r.cent_10_20s), 1), sp=None if np.isnan(r.catalog_S_minus_P_s) else float(r.catalog_S_minus_P_s))
               for r in t.itertuples()]
e = t[t.source_id == 3214388]
O['move'] = [[r.station, round(gps2dist_azimuth(46.61817, -120.69683, r.lat, r.lon)[0] / 1e3, 1), float(r.t)] for r in e.itertuples()]
cols = [f'qxn_esec_exp_{l}' for l in lab]
am = c[cols].idxmax(axis=1).str.replace('qxn_esec_exp_', '')
O['control'] = dict(n=len(c), **{l: int((am == l).sum()) for l in lab}, mean={l: round(float(c[f'qxn_esec_exp_{l}'].mean()), 3) for l in lab})
far = ev[ev.first_dist_km > 50]
O['clean'] = dict(n_events=len(far), n_all=len(ev), roles=far.role.value_counts().to_dict(),
                  traces=ex.split.value_counts().to_dict(), reasons=ex.reason.value_counts().to_dict(), n_traces=len(ex),
                  volc=far.volcano.value_counts().to_dict(), single=int((far.n_sta == 1).sum()),
                  top=[[r.first_stas, round(r.first_dist_km), int(r.n_sta), str(r.time)[:10], r.role] for r in far.sort_values('first_dist_km', ascending=False).head(8).itertuples()],
                  hist=np.histogram(ev.first_dist_km.clip(upper=200), bins=np.arange(0, 205, 10))[0].tolist())
p = f'{R}/data/qc/clean_compare/summary.csv'
O['cmp'] = pd.read_csv(p).round(4).to_dict('records') if os.path.exists(p) else []
json.dump(O, open(f'{H}/eqcheck.json', 'w'), separators=(',', ':'))
print(len(O['traces']), O['control'], O['clean']['n_events'], len(O['cmp']))
