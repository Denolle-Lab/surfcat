"""Run the ESEC location methods, unchanged, on the NWAC events (scripts/nwac_onset.py): each
step imports the ESEC script and points its data folder at data/nwac_loc.

    pick     seisbench-310 env (GPU; weights need seisbench >= 0.11)  esec_locate.pick -> picks.csv
    locate   surface env        esec_locate.locate      -> locations.csv, picks_used.csv
    env      enveloc env        esec_diag.env           -> diag/env_times.csv, diag/xcor_pairs.csv
    enveloc  enveloc env        esec_enveloc.main       -> enveloc.csv
    xcor     enveloc env        esec_xcor_surface.main  -> combine/xcor/<eventid>.npz
    compare  surface env        esec_diag.compare       -> diag/locations_all.csv
    combine  surface env        esec_combine.main       -> combine/locations.csv
    figures  surface env        esec_locate.figures     -> figures/<err>km_esec<eventid>.png
AmpLoc is Rainier-only and no accepted NWAC event is at Rainier, so an empty amploc.csv stands
in. DEM tiles are shared with data/esec_loc (symlink). The NWAC point is events.csv
latitude/longitude: it only sets the km frame and the err_km columns.

    ~/miniconda3/envs/<env>/bin/python scripts/nwac_loc.py <step>
"""
import argparse
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'nwac_loc')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
AMP_COLS = ['eventid', 'event_key', 'freq', 'win', 'amplitude', 'latitude', 'longitude']


def setup():
    dem = os.path.join(OUT, 'dem_tiles')
    if not os.path.exists(dem):
        os.symlink(os.path.join(REPO, 'data', 'esec_loc', 'dem_tiles'), dem)
    amp = os.path.join(OUT, 'amploc.csv')
    if not os.path.exists(amp):
        pd.DataFrame(columns=AMP_COLS).to_csv(amp, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['pick', 'locate', 'env', 'enveloc', 'xcor', 'compare', 'combine', 'figures'])
    ap.add_argument('--boot', type=int, default=200)
    a = ap.parse_args()
    setup()
    if a.step in ('pick', 'locate', 'figures'):
        import esec_locate as L
        L.OUT = OUT
        args = argparse.Namespace(boot=a.boot, max_res=L.MAX_RES, variants=None, suffix='')
        getattr(L, a.step)(args)
    elif a.step in ('env', 'compare'):
        import esec_diag as D
        import esec_enveloc as E
        import esec_locate as L
        D.OUT, D.DIAG, E.OUT, L.OUT = OUT, os.path.join(OUT, 'diag'), OUT, OUT
        getattr(D, a.step)(argparse.Namespace(events=None))
    elif a.step == 'enveloc':
        import esec_enveloc as E
        E.OUT = OUT
        E.main()
    elif a.step == 'xcor':
        import esec_enveloc as E
        import esec_xcor_surface as X
        E.OUT, X.OUT, X.DST = OUT, OUT, os.path.join(OUT, 'combine', 'xcor')
        X.main()
    elif a.step == 'combine':
        import esec_combine as C
        import esec_locate as L
        C.OUT, C.CMB, L.OUT = OUT, os.path.join(OUT, 'combine'), OUT
        C.main(argparse.Namespace(events=None))


if __name__ == '__main__':
    main()
