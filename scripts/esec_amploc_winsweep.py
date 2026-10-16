"""AmpLoc window-length sweep on the Mount Rainier ESEC events. AmpLoc's window (sara_int) is
15 s in rainier_config_full.yaml, a default nobody tested for these events. Re-runs AmpLoc
exactly as esec_amploc.py does, but with sara_int = 5, 10, 20, 30 s (15 s is the existing run,
amp_method_id 140), 6 Hz only, over the same span (ESEC start - 5 s .. + 115 s, so 24 / 12 /
6 / 4 windows), each under its own amp_method_id in the isolated DB (data/esec_loc/amploc_work):

    sara_int  5 -> 141, 10 -> 142, 20 -> 143, 30 -> 144

    WORKING_DIR=data/esec_loc/amploc_work ~/miniconda3/envs/amploc/bin/python scripts/esec_amploc_winsweep.py [--win 5 10 20 30] [--events ...]
Out: data/esec_loc/amploc_win/amploc_w<sec>.csv (every window; same columns as amploc.csv)

AmpLoc reads each station's SARA amplitude with tr.slice(t - 5, t + 5) and skips the station if
that returns more than one sample, which assumes windows longer than 10 s: at 5 and 10 s every
station is skipped. For this run only (in memory, upstream files untouched) the half-width is set
to min(5, sara_int / 2 - 0.1) in locgrid.parallel_grid_locs and SpatialAmp.convert_stream; for
15 s and longer it stays 5 s, i.e. the code is unchanged.
"""
import argparse
import copy
import inspect
import textwrap
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from obspy import UTCDateTime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
DST = os.path.join(OUT, 'amploc_win')
WORK = os.path.join(OUT, 'amploc_work')
CFG = os.path.join(WORK, 'config', 'rainier_config_full.yaml')
DB = os.path.join(WORK, 'data', 'rainier', 'amp_rainier.db')
PRE, SPAN = 5, 120
IDS = {5: 141, 10: 142, 20: 143, 30: 144}
RAINIER = (46.85194, -121.76009)
sys.path.insert(0, os.path.expanduser('~/pnw_seismic_event_detection/src'))


_SRC = {}


def patch_halfwidth(hw):
    """Re-define the two functions that read one SARA sample per station with half-width hw.
    The original sources are read once; after a patch, inspect would return the wrong lines."""
    from amploc.lib.calc import all_amp_locate, locgrid, spatial_amp
    old = 't - 5, endtime=t + 5'
    if not _SRC:
        _SRC['grid'] = textwrap.dedent(inspect.getsource(locgrid.parallel_grid_locs))
        _SRC['conv'] = textwrap.dedent(inspect.getsource(spatial_amp.SpatialAmp.convert_stream))
        assert _SRC['grid'].count(old) == 1 and _SRC['conv'].count(old) == 1
    new = f't - {hw}, endtime=t + {hw}'
    exec(compile(_SRC['grid'].replace(old, new), locgrid.__file__, 'exec'), locgrid.__dict__)
    all_amp_locate.parallel_grid_locs = locgrid.parallel_grid_locs
    ns = {}
    exec(compile(_SRC['conv'].replace(old, new), spatial_amp.__file__, 'exec'), spatial_amp.__dict__, ns)
    spatial_amp.SpatialAmp.convert_stream = ns['convert_stream']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win', type=int, nargs='*', default=list(IDS))
    ap.add_argument('--events', type=int, nargs='*')
    args = ap.parse_args()
    os.environ.setdefault('TQDM_DISABLE', '1')
    from amploc.interface_helper import load_config, get_paths, create_data_paths
    import amploc_pnwstore
    amploc_pnwstore.install()
    from amploc.lib.calc.all_amp_locate import run_amp_config
    base = load_config(CFG)
    assert int(base['amp_method_id']) == 140 and int(base['sara_int']) == 15
    create_data_paths(get_paths(base))
    os.makedirs(DST, exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])
    d = np.hypot((ev.longitude - RAINIER[1]) * 111.32 * np.cos(np.radians(RAINIER[0])), (ev.latitude - RAINIER[0]) * 110.57)
    ev = ev[d <= 25]
    if args.events:
        ev = ev[ev.eventid.isin(args.events)]
    for w in args.win:
        cfg = copy.deepcopy(base)
        cfg['sara_int'], cfg['amp_method_id'], cfg['freq'] = w, IDS[w], [6]
        hw = min(5, w / 2 - 0.1)
        patch_halfwidth(hw)                        # also re-sets 5 s after a shorter window ran
        print(w, 's window, sample half-width', hw, flush=True)
        with sqlite3.connect(DB) as c:
            c.execute('delete from amp_loc where amp_method_id = ?', (IDS[w],))
        for r in ev.itertuples():
            s = UTCDateTime(r.start.to_pydatetime()) - PRE
            try:
                run_amp_config(config=cfg, signal_start=s, signal_stop=s + SPAN,
                               noise_start=s - cfg['noise_window'], noise_stop=s)
                status = 'ok'
            except SystemExit:
                status = 'no_data'
            except Exception as ex:  # noqa: BLE001
                status = repr(ex)[:80]
            print(w, 's', r.eventid, r.name, status, flush=True)
        with sqlite3.connect(DB) as c:
            a = pd.read_sql('select * from amp_loc where amp_method_id = ?', c, params=(IDS[w],))
        a['t'] = pd.to_datetime(a.start_time)
        rows = []
        for r in ev.itertuples():
            s = r.start - pd.Timedelta(seconds=PRE)
            k = a[(a.t >= s - pd.Timedelta(seconds=1)) & (a.t < s + pd.Timedelta(seconds=SPAN))]
            rows.append(k.assign(eventid=r.eventid, win=((k.t - s).dt.total_seconds() // w).astype(int), win_s=w))
        out = pd.concat(rows)
        out.to_csv(os.path.join(DST, f'amploc_w{w}.csv'), index=False)
        print(w, 's done:', out.groupby('eventid').size().describe().round(1).to_dict(), flush=True)


if __name__ == '__main__':
    main()
