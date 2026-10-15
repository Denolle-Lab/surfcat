"""env-loc (enveloc XCOR) locations for the ESEC events, on the waveforms already fetched
by esec_fetch_waveforms.py. Processing is copied from
~/pnw_seismic_event_detection/src/locate_events.py (preprocess_and_locate): vertical
channels, gaps dropped, demean, 5 s taper, 50 Hz, 1-8 Hz bandpass, robust envelope
SNR >= 5, envelope at 5 Hz, 0.2 Hz lowpass, 10 s trimmed at each end, XCOR defaults.
Window: ESEC start - 20 s .. + 200 s (locate_events.py uses detection start + 0..200 s).

Run in the `enveloc` env:
    ~/miniconda3/envs/enveloc/bin/python scripts/esec_enveloc.py
Out: data/esec_loc/enveloc.csv
"""
import contextlib
import io
import os

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read
from obspy.core.util import AttribDict
from obspy.signal.filter import envelope
from scipy.signal import hilbert

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
PRE, POST = 20, 200
FREQMIN, FREQMAX, LOWPASS, DT = 1.0, 8.0, 0.2, 10
FS_WF, FS_ENV, SNR_MIN = 50.0, 5.0, 5.0
PREF = ['HH', 'BH', 'EH']


def snr(tr, q=0.99):
    env = np.abs(hilbert(np.nan_to_num(tr.data.astype(float))))
    med = np.median(env)
    return float(np.quantile(env, q) / med) if med > 1e-12 else np.nan


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lon2 - lon1) * 111.32 * np.cos(np.radians(lat1)), (lat2 - lat1) * 110.57)


def envelopes(r, sta):
    """(filtered 1-8 Hz stream, smoothed envelope stream or None) for one events.csv row,
    exactly as XCOR gets them; None if the waveform file is missing."""
    p = os.path.join(OUT, 'waveforms', str(r.eventid), 'event.mseed')
    if not os.path.exists(p):
        return None, None
    t = UTCDateTime(r.start.to_pydatetime())
    st0 = read(p).select(channel='??Z')
    st = Stream()
    for ns in sorted({(tr.stats.network, tr.stats.station) for tr in st0}):
        s = st0.select(network=ns[0], station=ns[1])
        band = next((b for b in PREF if s.select(channel=b + 'Z')), None)
        s = s.select(channel=band + 'Z').copy() if band else Stream()
        if len(s) != 1 or ns not in sta.index:                # gaps -> dropped, as in locate_events.py
            continue
        tr = s[0]
        tr.trim(t - PRE, t + POST)
        if tr.stats.npts < 60 * tr.stats.sampling_rate:
            continue
        tr.stats.coordinates = AttribDict(latitude=sta.loc[ns].lat, longitude=sta.loc[ns].lon,
                                          elevation=sta.loc[ns].elev_m)
        st += tr
    f = st.copy()
    f.detrend('demean')
    f.taper(max_percentage=None, max_length=5)
    f.resample(FS_WF)
    f.filter('bandpass', freqmin=FREQMIN, freqmax=FREQMAX, corners=3, zerophase=True)
    f = Stream([tr for tr in f if np.isfinite(snr(tr)) and snr(tr) >= SNR_MIN])
    if len(f) < 3:
        return f, None
    e = f.copy()
    for tr in e:
        if tr.stats.npts % 2 == 1:
            tr.trim(tr.stats.starttime, tr.stats.endtime + 1.0 / tr.stats.sampling_rate, pad=True, fill_value=0)
        tr.data = envelope(tr.data)
        tr.resample(FS_ENV)
    e.filter('lowpass', freq=LOWPASS)
    e.trim(f[0].stats.starttime + DT, f[0].stats.endtime - DT)
    return f, e


def main():
    from enveloc.core import XCOR
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv')).set_index(['net', 'sta'])
    rows = []
    for r in ev.itertuples():
        f, e = envelopes(r, sta)
        if f is None:
            continue
        row = dict(eventid=r.eventid, name=r.name, n_traces=len(f), lat=np.nan, lon=np.nan)
        if e is not None:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    loc = XCOR(e, plot=False, interact=False).locate()
                row.update(lat=float(loc.latitude), lon=float(loc.longitude),
                           depth_km=float(getattr(loc, 'depth', np.nan) or np.nan),
                           stations=' '.join(tr.stats.station for tr in e))
            except Exception as ex:  # noqa: BLE001
                row['error'] = repr(ex)[:120]
        if np.isfinite(row['lat']):
            row['err_km'] = km(r.latitude, r.longitude, row['lat'], row['lon'])
        rows.append(row)
        print(r.eventid, r.name, len(f), f"{row.get('err_km', np.nan):.1f} km", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'enveloc.csv'), index=False)
    print(d.err_km.describe().round(2))


if __name__ == '__main__':
    main()
