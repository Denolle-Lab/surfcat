"""Dashboard section #xproc (14 Oct): how each location method computes a location, step by
step, on two ESEC events. Bundles data/esec_loc/process/<eventid>_{pick,env,amp}.json
(scripts/esec_loc_process.py) into xproc.json; build.py inlines it as __XPROC__. The map
background, stations and final locations come from xloc.json (section 19)."""
import json
import os

R = os.path.expanduser('~/surfcat')
H = os.path.dirname(os.path.abspath(__file__))
P = f'{R}/data/esec_loc/process'
EV = [(177, 'Liberty Cap rock/ice fall, 2020 (all methods within 2 km)'),
      (176, 'Carbon Glacier snow avalanche, 2020 (picks 11 km off)')]
out = dict(ev=[dict(id=e, label=lab, **{k: json.load(open(f'{P}/{e}_{k}.json')) for k in ('pick', 'env', 'amp')}) for e, lab in EV])
open(f'{H}/xproc.json', 'w').write(json.dumps(out, separators=(',', ':')))
print('json bytes', os.path.getsize(f'{H}/xproc.json'))
