"""Replace clips whose PNWstore copy lacks the vertical with the EarthScope copy.

The 2026-09-21 retrieval sent a pick to the EarthScope fallback only when
PNWstore returned nothing.  A partial return, horizontals without the
vertical, was kept as is, and training_set.py then drops the clip.  Audit on
2026-09-29: UW.LEBA and UW.TKEY on 2022-07-07 have HHZ on EarthScope but not
in PNWstore.  (UW.RCM June-Sept 2015 has no EHZ in either archive.)

The PNWstore file is kept next to the new one as <name>.pnwstore.

Usage:  python scripts/fetch_su_missing_vertical.py
"""
import os
import shutil

import pandas as pd
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client

SKIPPED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'data', 'su_picker_v1', 'skipped.csv')
TARGETS = '/home/ak287/phasenet-retrain/data/su_retrieval_targets.csv'

client = Client('EARTHSCOPE', timeout=120)
tgt = pd.read_csv(TARGETS)
skipped = pd.read_csv(SKIPPED)
for path in skipped.path:
    net, sta, rest = os.path.basename(path).split('.', 2)
    band = rest[:2]
    orid = int(os.path.basename(os.path.dirname(path)))
    r = tgt[(tgt.orid == orid) & (tgt.net == net) & (tgt.sta == sta)
            & (tgt.seedchan.str[:2] == band)].iloc[0]
    try:
        st = client.get_waveforms(net, sta, '*', band + '?',
                                  UTCDateTime(r.starttime), UTCDateTime(r.endtime))
    except Exception:                                  # noqa: BLE001
        print(f'{os.path.basename(path)}: no data on EarthScope')
        continue
    if not st.select(component='Z'):
        print(f'{os.path.basename(path)}: EarthScope has no vertical either '
              f'({",".join(sorted({tr.stats.channel for tr in st}))})')
        continue
    old = sorted({tr.stats.channel for tr in read(path, headonly=True)})
    shutil.copy2(path, path + '.pnwstore')
    st.merge(method=1, fill_value=None)
    st.split().write(path, format='MSEED')
    print(f'{os.path.basename(path)}: {",".join(old)} -> '
          f'{",".join(sorted({tr.stats.channel for tr in st}))}')
