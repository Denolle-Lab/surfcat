"""AmpLoc (Thelen et al.) on the Mount Rainier ESEC events, using the Rainier station
corrections built in ~/pnw_seismic_event_detection (rainier_config_full.yaml: 3 and 6 Hz,
Q 200, beta 3.5 km/s, sara_int 15 s, no SNR/quality gates). AmpLoc corrections exist only
for Rainier, so the other volcanoes are not located here.

Runs on an isolated copy of the AmpLoc working dir (data/esec_loc/amploc_work: database,
corrections, station file), amp_method_id 140, so the original amp_rainier.db is untouched.
Window per event: ESEC start - 5 s .. + 115 s = 8 sliding 15 s locations (trajectory);
noise = the 120 s before.

    WORKING_DIR=data/esec_loc/amploc_work ~/miniconda3/envs/amploc/bin/python scripts/esec_amploc.py
Out: data/esec_loc/amploc.csv (every window and frequency)
"""
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from obspy import UTCDateTime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
WORK = os.path.join(OUT, 'amploc_work')
CFG = os.path.join(WORK, 'config', 'rainier_config_full.yaml')
DB = os.path.join(WORK, 'data', 'rainier', 'amp_rainier.db')
METHOD_ID, PRE, N_WIN = 140, 5, 8
RAINIER = (46.85194, -121.76009)
sys.path.insert(0, os.path.expanduser('~/pnw_seismic_event_detection/src'))


def main():
    os.environ.setdefault('TQDM_DISABLE', '1')
    from amploc.interface_helper import load_config, get_paths, create_data_paths
    import amploc_pnwstore
    amploc_pnwstore.install()
    from amploc.lib.calc.all_amp_locate import run_amp_config
    cfg = load_config(CFG)
    assert int(cfg['amp_method_id']) == METHOD_ID
    create_data_paths(get_paths(cfg))
    with sqlite3.connect(DB) as c:
        c.execute('delete from amp_loc where amp_method_id = ?', (METHOD_ID,))
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])
    d = np.hypot((ev.longitude - RAINIER[1]) * 111.32 * np.cos(np.radians(RAINIER[0])), (ev.latitude - RAINIER[0]) * 110.57)
    ev = ev[d <= 25]
    print(len(ev), 'Rainier events', flush=True)
    for r in ev.itertuples():
        s = UTCDateTime(r.start.to_pydatetime()) - PRE
        try:
            run_amp_config(config=cfg, signal_start=s, signal_stop=s + N_WIN * int(cfg['sara_int']),
                           noise_start=s - cfg['noise_window'], noise_stop=s)
            status = 'ok'
        except SystemExit:
            status = 'no_data'
        except Exception as ex:  # noqa: BLE001
            status = repr(ex)[:80]
        print(r.eventid, r.name, status, flush=True)
    with sqlite3.connect(DB) as c:
        a = pd.read_sql('select * from amp_loc where amp_method_id = ?', c, params=(METHOD_ID,))
    a['t'] = pd.to_datetime(a.start_time)
    rows = []
    for r in ev.itertuples():
        s = r.start - pd.Timedelta(seconds=PRE)
        k = a[(a.t >= s - pd.Timedelta(seconds=1)) & (a.t < s + pd.Timedelta(seconds=N_WIN * 15))]
        rows.append(k.assign(eventid=r.eventid, win=((k.t - s).dt.total_seconds() // 15).astype(int)))
    out = pd.concat(rows)
    out.to_csv(os.path.join(OUT, 'amploc.csv'), index=False)
    print(out.groupby('eventid').size().describe())


if __name__ == '__main__':
    main()
