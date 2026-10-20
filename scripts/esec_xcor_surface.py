"""env-loc (enveloc XCOR) misfit surfaces for esec_combine.py: re-runs XCOR exactly as
esec_enveloc.py did, checks the location matches enveloc.csv, and saves the misfit grid
(minimum over depth) on XCOR's own lat/lon nodes (0.04 deg, ~4.4 x 3 km).

    ~/miniconda3/envs/enveloc/bin/python scripts/esec_xcor_surface.py
Out: data/esec_loc/combine/xcor/<eventid>.npz (lats, lons, misfit[lat, lon], n_sta, lat, lon)
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
DST = os.path.join(OUT, 'combine', 'xcor')
sys.path.insert(0, os.path.join(REPO, 'scripts'))


def main():
    from enveloc.core import XCOR
    import esec_enveloc as E
    os.makedirs(DST, exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv')).set_index(['net', 'sta'])
    ref = pd.read_csv(os.path.join(OUT, 'enveloc.csv')).set_index('eventid')
    ref = ref[np.isfinite(ref.lat)]
    for r in ev[ev.eventid.isin(ref.index)].itertuples():
        f, en = E.envelopes(r, sta)
        with contextlib.redirect_stdout(io.StringIO()):
            xc = XCOR(en, plot=False, interact=False)
            loc = xc.locate()
        ok = abs(loc.latitude - ref.loc[r.eventid, 'lat']) < 1e-6 and abs(loc.longitude - ref.loc[r.eventid, 'lon']) < 1e-6
        mis = np.reshape(xc.misfit, xc._grid['LON'].shape, order='F').min(axis=2)
        np.savez_compressed(os.path.join(DST, f'{r.eventid}.npz'), lats=xc.grid_size['lats'], lons=xc.grid_size['lons'],
                            misfit=mis, n_sta=len(en), lat=loc.latitude, lon=loc.longitude)
        print(r.eventid, len(en), 'stations', 'matches enveloc.csv' if ok else 'MISMATCH', flush=True)


if __name__ == '__main__':
    main()
