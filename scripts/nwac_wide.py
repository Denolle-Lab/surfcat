"""NWAC location test, round 2: more NWAC avalanches, timed from other sources where possible.

candidates  NWAC records (live API, data/reference/nwac/avalanches.csv, and the archived
            2021-2023 reports, archive.csv) at Rainier / St Helens / Hood: D >= 2.5 (or in
            WES_TIME), a single avalanche, a specific place name or a photo, observer pin <= 20 km
            from the summit, not in round 1. Search window: +-15 min around a time from Wes's
            catalog (WES_TIME, UTC), +-60 min around an archived report's own time, else (local
            time, America/Los_Angeles) the occurrence day when NWAC marks the date as known, or
            the reported date and the two days before, overridden where the comments narrow or move
            it (WINDOWS, quoted from the comments). Plus idtest rows: the timed round-1 avalanches
            searched as if only the date were known.
            Baker / Adams / Glacier Peak are left out: 1-3 stations within 20 km.
scan        per volcano, the union of the search windows: vertical channels of the stations
            within NET_KM of the summit, 1-8 Hz, 10 s RMS envelope at 1 sample/s, hour by hour
            (PNWstore to 2022, EarthScope FDSN from 2023); raw data are not kept.
detect      per candidate: SNR = envelope / its 1 h running median; network statistic = the
            K_STA-th largest station log10 SNR, SMOOTH_S s running mean (network_stat); detections =
            >= MIN_DUR s above ON_SNR. Earthquakes are removed with
            ComCat (local/regional M >= 1 within 300 km, P arrival -10 .. +120 s; M >= 6 anywhere,
            30 min after origin), and round-1 avalanches are masked (they belong to other NWAC
            records). The candidate's event = the detection with the largest area (sum of log10
            SNR above ON_SNR), which favours long emergent signals. dominance = top / second area;
            shared = another candidate picked the same detection. The NWAC location is not used.
fetch       for timed candidates only (FETCH_RULES; date windows pick the wrong signal too often, see
            the idtest rows): ESEC-style window (start -180 .. +420 s), every station within 40 km
            of the summit, three components; writes data/nwac_loc/events.csv = round 1 + these.
idfig       dashboard figure: three 72 h identification-test windows (data/nwac_loc/wide/idtest_examples.png)

    ~/miniconda3/envs/surface/bin/python scripts/nwac_wide.py candidates|scan|detect|fetch|idfig
Out: data/nwac_loc/wide/{candidates.csv, env/*.npz, detections.csv, figures/}
"""
import argparse
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'nwac_loc')
WIDE = os.path.join(OUT, 'wide')
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959)}
VOLC_NAME = {'rainier': 'Mt Rainier', 'sthelens': 'Mt St Helens', 'hood': 'Mt Hood'}
TZ = 'America/Los_Angeles'
NET_KM, MAX_NET = 15.0, 20
ON_SNR, MIN_DUR, MERGE_GAP = 2.0, 30, 10
K_STA, SMOOTH_S = 3, 30
PRE, POST, RADIUS_KM = 180, 420, 40.0
PNWSTORE_LAST_YEAR = 2022
GENERIC = r'^(mt\.? ?|mount )?(rainier|st\.? helens|hood)$|various|national park$|^nan$'
# search windows from the comments (local dates, end inclusive); None = leave the record out
WINDOWS = {
    ('2023-12-30', 'Nisqually Icefalls'): ('2023-12-29', '2023-12-31'),   # "not there the day before"
    ('2024-01-19', 'Rainier: Cowlitz Chimneys'): ('2024-01-16', '2024-01-19'),  # "warm up early on 1/19 ... or this week"
    ('2024-02-29', 'Mount Rainier National Park - near Meany'): ('2024-02-28', '2024-03-01'),  # "2/29, give or take a day"
    ('2024-02-29', 'Mount St. Helens - Sugarbowl'): ('2024-02-26', '2024-03-03'),  # "between 2/26 and 3/3"
    ('2024-03-04', 'The Basalts'): ('2024-03-04 04:00', '2024-03-04 11:00'),  # "morning artillery mission"
    ('2024-12-29', 'Newton Canyon'): ('2024-12-28', '2024-12-29'),         # "during our heavy loading on 12/29"
    ('2025-01-05', 'Newton Canyon'): ('2025-01-01', '2025-01-05'),         # "early January natural cycle"
    ('2025-02-18', "Mt Hood Meadows Ski Area: Upper Heather"): ('2025-02-18 04:00', '2025-02-18 11:00'),  # artillery
    ('2025-03-26', 'White River Canyon'): ('2025-03-25 18:00', '2025-03-26 15:00'),  # "overnight Tuesday or early/mid Wednesday"
    ('2026-01-08', 'Newton Clark Headwall'): ('2026-01-06', '2026-01-08'),  # "stormy period on Jan 6-8th"
    ('2026-02-08', 'Mt St Helens just west of climbing route'): ('2026-02-06', '2026-02-08'),  # "a day or two old"
    ('2026-02-09', 'Elevator @ Mt Hood Meadows'): ('2026-02-09 04:00', '2026-02-09 12:00'),  # explosive control
    ('2026-02-26', 'Upper White River Canyon'): ('2026-02-23 12:00', '2026-02-25 12:00'),  # "ran on 2/24 during the warming"
    ('2026-03-02', 'Sunshine Headwall'): ('2026-02-24', '2026-02-25'),     # "natural cycle on the 24th"
    ('2026-03-14', 'Above Pulpit Rock'): ('2026-03-12', '2026-03-14'),     # "between the 12th and 14th"
}
# Wes Thelen's catalog (~/surface_events/events/Wes_Cat_*.csv to 2022, docs/surfaceFlows_thelen_20250821.xlsx
# to 2025; times UTC) ties a seismic signal to an NWAC report: that time replaces the date window
# (+-15 min). 'Wes time' = Wes links or confirms that report, or his only event in the report's window;
# 'Wes remark' = chosen among several Wes events by his side-of-mountain remark (itself a seismic guess)
WES_TIME = {
    '20211223_mt-hood-newton-clark-headwall': ('2021-12-23 16:45', 'Wes time'),  # "Possible tie to confirmed avalanche in Clark Canyon (D4). No other possible signal."
    '20220228_white-river-canyon': ('2022-02-28 20:25', 'Wes time'),             # "Likely related to event in White River (D3.5)" + this page's link
    '20220305_mount-st-helens': ('2022-03-05 21:00:10', 'Wes time'),             # "Verified D2.5 avalanche (public-obs/12233) Only a small signal on HSR"
    'de72edfa-4083-46dd-8946-03423a157d00': ('2024-05-10 03:28:30', 'Wes time'),  # "White River Confirmed D3"
    '91f9c1b0-2f0e-49cc-a8c7-0cfabd86ed08': ('2024-02-23 11:42:30', 'Wes time'),  # "Crater Rock Avalanche (verified by PMR report). D3-" (NWAC: 2/22, D2)
    'f90ec4fe-ca6d-4e1f-ad83-0b791d0443b8': ('2025-01-05 16:54', 'Wes time'),     # his only event in "our early January natural cycle": "East side avalanche"
    '9064ccda-afe7-44f8-8cb7-cdd1e2cbb251': ('2024-12-29 06:59:30', 'Wes remark'),  # "E. side or NE side" (the day's other: "N. side")
    'd24343af-d185-480e-bc4e-57db637061aa': ('2024-02-29 23:40', 'Wes remark'),   # "into Abraham Plains (N. of EDM based on locs)", 1 of 4 in 2/26-3/3
}
# Wes's notes that bear on a report without timing it (kept as a check on the date-window pick)
WES_NOTE = {'20220228_clark-canyon': 'Wes: "Clark Canyon Avalanche w/ no obvious seismic signal. Very windy." (White River D3.5 signal 20:25 UTC that day)'}
ROUND1 = {  # round-1 records whose +-30/60 min window missed the signal, searched again more widely
    'nwac20251210_hood': ('2025-12-09 12:00', '2025-12-10'),   # "signal ... December 10th at 9 am": whole day
    'nwac20240301_hood': ('2024-03-01 04:00', '2024-03-01 10:00'),  # artillery mission morning
}


def km(lat, lon, lat0, lon0):
    return np.hypot((np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57)


def utc(s, end=False):
    t = pd.Timestamp(s)
    if end and len(str(s)) <= 10:                      # a bare date as the end: through midnight
        t = t + pd.Timedelta(days=1)
    return t.tz_localize(TZ).tz_convert('UTC').tz_localize(None)


# ------------------------------------------------------------------------------ candidates
def candidates(args):
    os.makedirs(WIDE, exist_ok=True)
    r1 = pd.read_csv(os.path.join(OUT, 'candidates.csv'))
    rows = []
    a = pd.read_csv(os.path.join(REPO, 'data/reference/nwac/avalanches.csv'))
    a = a.assign(source='api', n=a.number, place=a.location_name.astype(str), dk=a.date_known == True)  # noqa: E712
    srcs = [a]
    arch = os.path.join(REPO, 'data/reference/nwac/archive.csv')
    if os.path.exists(arch):
        b = pd.read_csv(arch)
        b = b.assign(source='archive', id=b.slug, n=pd.to_numeric(b.number, errors='coerce'), place=b.location.astype(str),
                     dk=b.time.notna(), comments=b.comments, avalanche_type=b.type, trigger=b.trigger,
                     elevation=b.elevation, date=b.date.astype(str))
        srcs.append(b)
    for d in srcs:
        d = d[d.volcano.isin(list(SUMMITS)) & (d.summit_km <= 20) & ((d.d_num >= 2.5) | d.id.isin(WES_TIME)) & (d.n == 1)]
        generic = d.place.str.strip().str.lower().str.match(GENERIC)
        d = d[(~generic | (d.n_media >= 1)) & ~d.id.isin(r1.nwac_id)]      # a generic name needs a photo
        for r in d.itertuples():
            key = (r.date, r.place.strip())
            if r.id in WES_TIME:
                t, rule = pd.Timestamp(WES_TIME[r.id][0]), WES_TIME[r.id][1]
                w0, w1 = t - pd.Timedelta(minutes=15), t + pd.Timedelta(minutes=15)
            elif r.source == 'archive' and isinstance(getattr(r, 'time', None), str):
                t = pd.Timestamp(f'{r.date} {r.time}')                   # archived report with a time (local)
                w0, w1, rule = str(t - pd.Timedelta(minutes=60)), str(t + pd.Timedelta(minutes=60)), 'archive time'
            elif key in WINDOWS:
                w0, w1 = WINDOWS[key]
                rule = 'comment'
            elif r.dk:
                w0, w1, rule = r.date, r.date, 'date known'
            else:
                w0, w1, rule = str((pd.Timestamp(r.date) - pd.Timedelta(days=2)).date()), r.date, 'date -2 d'
            rows.append(dict(eventid=f'nwac{r.date.replace("-", "")}_{r.volcano}_{re.sub(r"[^a-z]", "", r.place.lower())[:12]}',
                             source=r.source, nwac_id=r.id, volcano=r.volcano, name=r.place.strip(), d_size=r.d_num,
                             trigger=r.trigger, avalanche_type=r.avalanche_type, latitude=r.lat, longitude=r.lon,
                             summit_km=r.summit_km, window_rule=rule,
                             scan_start=w0 if rule.startswith('Wes') else utc(w0),
                             scan_end=w1 if rule.startswith('Wes') else utc(w1, end=True),
                             wes_note=WES_NOTE.get(r.id), comments=re.sub(r'\s+', ' ', str(r.comments))[:300]))
    for eid, (w0, w1) in ROUND1.items():
        r = r1.set_index('eventid').loc[eid]
        rows.append(dict(eventid=eid + '_wide', source='api', nwac_id=r.nwac_id, volcano=r.volcano, name=r['name'],
                         d_size=r.d_size, trigger=r.trigger, avalanche_type=r.avalanche_type, latitude=r.latitude,
                         longitude=r.longitude, summit_km=r.summit_km, window_rule='round 1 missed', scan_start=utc(w0),
                         scan_end=utc(w1, end=True), comments=r.comments))
    # identification test: the timed round-1 avalanches searched as if only the date were known
    det = pd.read_csv(os.path.join(OUT, 'detections.csv'), parse_dates=['start'])
    for r in det[det.det_ok].itertuples():
        day = str(r.start.tz_localize('UTC').tz_convert(TZ).date())
        for tag, w0 in (('24', day), ('72', str((pd.Timestamp(day) - pd.Timedelta(days=2)).date()))):
            rows.append(dict(eventid=f'{r.eventid}_idtest{tag}', source='idtest', nwac_id=r.nwac_id, volcano=r.volcano,
                             name=r.name, d_size=r.d_size, trigger=r.trigger, avalanche_type=r.avalanche_type,
                             latitude=r.latitude, longitude=r.longitude, summit_km=r.summit_km,
                             window_rule=f'id test {tag} h', scan_start=utc(w0), scan_end=utc(day, end=True),
                             true_start=r.start, comments=r.comments))
    c = pd.DataFrame(rows).drop_duplicates('eventid').sort_values('scan_start').reset_index(drop=True)
    c['hours'] = ((c.scan_end - c.scan_start).dt.total_seconds() / 3600).round(1)
    c.to_csv(os.path.join(WIDE, 'candidates.csv'), index=False)
    print(c[['eventid', 'source', 'd_size', 'window_rule', 'scan_start', 'hours']].to_string())
    print(len(c), 'candidates;', c.groupby('volcano').size().to_dict())


def intervals(c):
    """Union of the search windows per volcano: [(volcano, start, end)]."""
    out = []
    for v, g in c.groupby('volcano'):
        g = g.sort_values('scan_start')
        s, e = g.scan_start.iloc[0], g.scan_end.iloc[0]
        for r in g.iloc[1:].itertuples():
            if r.scan_start <= e:
                e = max(e, r.scan_end)
            else:
                out.append((v, s, e))
                s, e = r.scan_start, r.scan_end
        out.append((v, s, e))
    return out


# ------------------------------------------------------------------------------------ scan
PREF = ['HH', 'BH', 'EH']
RMS_S = 10


def net_inventory(volcano):
    """Vertical-channel epochs of every station within NET_KM of the summit, 2021-2026 (FDSN
    station service, cached): the scan uses the stations operating in each hour."""
    from obspy import UTCDateTime, read_inventory
    from obspy.clients.fdsn import Client
    p = os.path.join(WIDE, f'stations_{volcano}.xml')
    if not os.path.exists(p):
        Client('IRIS').get_stations(latitude=SUMMITS[volcano][0], longitude=SUMMITS[volcano][1], maxradius=NET_KM / 111.19,
                                    starttime=UTCDateTime('2021-01-01'), endtime=UTCDateTime('2026-12-31'),
                                    channel='?HZ', level='channel').write(p, format='STATIONXML')
    return read_inventory(p)


def net_stations(inv, volcano, t):
    """(net, sta) operating at t with a >= 20 Hz vertical channel, nearest first, at most MAX_NET."""
    rows = []
    for net in inv:
        for sta in net:
            if any(ch.sample_rate >= 20 and ch.start_date <= t and (ch.end_date is None or ch.end_date >= t) for ch in sta):
                rows.append((float(km(sta.latitude, sta.longitude, *SUMMITS[volcano])), net.code, sta.code))
    return [(n, s) for _, n, s in sorted(set(rows))[:MAX_NET]]


def chunk_stream(stas, t0, t1, pnw, fdsn):
    """Vertical channels for (net, sta) pairs: PNWstore to 2022 (each request ends before the next
    midnight, see cont_pick.pnwstore_fetch), EarthScope FDSN bulk after."""
    import time
    from obspy import Stream, UTCDateTime
    st = Stream()
    if t0.year <= PNWSTORE_LAST_YEAR:
        for net, sta in stas:
            day = UTCDateTime(t0.date)
            while day < t1:
                try:
                    st += pnw.get_waveforms(network=net, station=sta, channel='?HZ', starttime=max(t0, day),
                                            endtime=min(t1, day + 86400 - 0.001))
                except Exception:  # noqa: BLE001
                    pass
                day += 86400
        return st
    for k in range(4):
        try:
            return fdsn.get_waveforms_bulk([(n, s, '*', '?HZ', t0, t1) for n, s in stas])
        except Exception as e:  # noqa: BLE001
            if 'No data' in str(e) or '204' in str(e):
                return Stream()
            time.sleep(10 * (k + 1))
    return Stream()


def env_1hz(st, t0, n):
    """{NET.STA: 1-8 Hz 10 s RMS envelope at 1 sample/s from t0 (n samples)}, gaps NaN."""
    from scipy.fft import next_fast_len
    from scipy.signal import hilbert
    out = {}
    for net, sta in sorted({(tr.stats.network, tr.stats.station) for tr in st}):
        s = st.select(network=net, station=sta)
        band = next((b for b in PREF if s.select(channel=b + 'Z')), None)
        if band is None:
            continue
        s = s.select(channel=band + 'Z').copy()
        for tr in s:
            tr.data = tr.data.astype(np.float64)        # int and float segments of one channel do not merge
        s.merge(method=1, fill_value=None)
        x = np.full(n, np.nan, np.float32)
        for tr in s.split():
            sr = tr.stats.sampling_rate
            if tr.stats.npts < 60 * sr or sr < 20:
                continue
            tr.detrend('demean')
            tr.taper(max_percentage=None, max_length=5)
            tr.filter('bandpass', freqmin=1.0, freqmax=8.0, corners=3, zerophase=True)
            d = tr.data.astype(float)
            e = np.abs(hilbert(d, N=next_fast_len(len(d)))[:len(d)]) ** 2
            k = int(RMS_S * sr)
            rms = np.sqrt(np.convolve(e, np.ones(k) / k, mode='same'))[::int(round(sr))]
            i0 = int(round(tr.stats.starttime - t0))
            lo, hi = max(i0 + 5, 0), min(i0 + len(rms) - 5, n)       # drop taper edges
            if hi > lo:
                x[lo:hi] = rms[lo - i0:hi - i0]
        if np.isfinite(x).any():
            out[f'{net}.{sta}'] = x
    return out


def hours_needed(c, volcano):
    hs = set()
    for r in c[c.volcano == volcano].itertuples():
        h = (r.scan_start - pd.Timedelta(hours=1)).floor('h')
        while h < r.scan_end + pd.Timedelta(hours=1):
            hs.add(h)
            h += pd.Timedelta(hours=1)
    return sorted(hs)


def scan(args):
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    from pnwstore.mseed import WaveformClient
    c = pd.read_csv(os.path.join(WIDE, 'candidates.csv'), parse_dates=['scan_start', 'scan_end'])
    if args.source:
        c = c[c.source.isin(args.source)]
    pnw, fdsn = WaveformClient(), Client('IRIS', timeout=600)
    for v in args.volcano or list(SUMMITS):
        d = os.path.join(WIDE, 'env', v)
        os.makedirs(d, exist_ok=True)
        inv = net_inventory(v)
        hs = hours_needed(c, v)
        todo = [h for h in hs if not os.path.exists(os.path.join(d, h.strftime('%Y%m%d%H') + '.npz'))]
        todo = todo[args.worker::args.nworkers]
        print(v, len(hs), 'hours,', len(todo), 'to scan', flush=True)
        for k, h in enumerate(todo):
            if os.path.exists(os.path.join(d, h.strftime('%Y%m%d%H') + '.npz')):
                continue
            t0 = UTCDateTime(h.to_pydatetime())
            stas = net_stations(inv, v, t0)
            st = chunk_stream(stas, t0 - 60, t0 + 3660, pnw, fdsn)
            E = env_1hz(st, t0, 3600)
            names = sorted(E)
            np.savez_compressed(os.path.join(d, h.strftime('%Y%m%d%H') + '.npz'), stations=np.array(names, dtype=str),
                                env=np.stack([E[n] for n in names]) if names else np.zeros((0, 3600), np.float32))
            if k % 24 == 0:
                print(v, h, f'{len(names)}/{len(stas)} stations', f'{k + 1}/{len(todo)}', flush=True)


# ---------------------------------------------------------------------------------- detect
def load_env(volcano, t0, t1):
    """(time index [s from t0], stations, env [n_sta, n_s]) from the hourly files over [t0, t1)."""
    hs = pd.date_range(t0.floor('h'), t1, freq='h', inclusive='left')
    blocks, names = [], set()
    for h in hs:
        p = os.path.join(WIDE, 'env', volcano, h.strftime('%Y%m%d%H') + '.npz')
        z = np.load(p) if os.path.exists(p) else None
        blocks.append((h, dict(zip(z['stations'], z['env'])) if z is not None else {}))
        names |= set(blocks[-1][1])
    names = sorted(names)
    out = np.full((len(names), len(hs) * 3600), np.nan, np.float32)
    for i, (h, b) in enumerate(blocks):
        for j, n in enumerate(names):
            if n in b:
                out[j, i * 3600:(i + 1) * 3600] = b[n]
    off = int((t0 - hs[0]).total_seconds()) if len(hs) else 0
    return names, out[:, off:off + int((t1 - t0).total_seconds())]


def comcat(volcano, t0, t1):
    """Origin time and expected P arrival at the summit (s), for earthquakes that can reach it."""
    import json
    import time
    import urllib.parse
    import urllib.request
    lat, lon = SUMMITS[volcano]
    rows = []
    for q in (dict(latitude=lat, longitude=lon, maxradiuskm=300, minmagnitude=1.0),
              dict(latitude=lat, longitude=lon, maxradiuskm=50, minmagnitude=-1.0),
              dict(minmagnitude=6.0)):
        q.update(format='geojson', starttime=(t0 - pd.Timedelta(hours=1)).isoformat(), endtime=t1.isoformat())
        url = 'https://earthquake.usgs.gov/fdsnws/event/1/query?' + urllib.parse.urlencode(q)
        for k in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    feats = json.load(r)['features']
                break
            except Exception:  # noqa: BLE001
                if k == 4:
                    raise
                time.sleep(15 * (k + 1))
        for f in feats:
            x, y, z = f['geometry']['coordinates']
            t = pd.Timestamp(f['properties']['time'], unit='ms')
            dist = float(km(y, x, lat, lon))
            if 'maxradiuskm' not in q:
                rows.append(dict(t=t, mag=f['properties']['mag'], dist=dist, t_lo=t, t_hi=t + pd.Timedelta(minutes=30)))
            else:
                tp = t + pd.Timedelta(seconds=np.hypot(dist, z) / 6.0)
                rows.append(dict(t=t, mag=f['properties']['mag'], dist=dist, t_lo=tp - pd.Timedelta(seconds=10),
                                 t_hi=tp + pd.Timedelta(seconds=120)))
    return pd.DataFrame(rows, columns=['t', 'mag', 'dist', 't_lo', 't_hi'])


def network_stat(E):
    """K_STA-th largest station log10 SNR (envelope / 1 h running median), SMOOTH_S s running mean.
    A long avalanche lights up the few stations near its path for minutes; the network median
    stays near noise when most stations are far or insensitive (Hood 2026-03-14 D4: median <= 2
    after 30 s, MHX/YOCR/HOOD 3-10 for 8 min)."""
    med = pd.DataFrame(E.T).rolling(3600, center=True, min_periods=600).median().values.T
    L = np.log10(np.clip(E / med, 1e-3, None))
    nval = np.isfinite(L).sum(0)
    kth = -np.sort(-np.where(np.isfinite(L), L, -np.inf), axis=0)[K_STA - 1]
    kth = np.where(nval >= K_STA, kth, np.nan)
    stat = pd.Series(kth).rolling(SMOOTH_S, center=True, min_periods=SMOOTH_S // 2).mean().values
    return stat, nval


def segments(stat, t0):
    on = np.log10(ON_SNR)
    above = np.nan_to_num(stat, nan=-9) >= on
    idx = np.flatnonzero(above)
    if not len(idx):
        return []
    runs, s, e = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e <= MERGE_GAP:
            e = i
        else:
            runs.append((s, e))
            s = e = i
    runs.append((s, e))
    out = []
    for s, e in runs:
        if e - s + 1 < MIN_DUR:
            continue
        seg = stat[s:e + 1]
        out.append(dict(start=t0 + pd.Timedelta(seconds=int(s)), dur_s=int(e - s + 1),
                        peak_snr=round(float(10 ** np.nanmax(seg)), 2),
                        area=round(float(np.nansum(np.clip(seg - on, 0, None))), 2)))
    return out


def detect(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = pd.read_csv(os.path.join(WIDE, 'candidates.csv'), parse_dates=['scan_start', 'scan_end'])
    r1 = pd.read_csv(os.path.join(OUT, 'detections.csv'), parse_dates=['start', 'det_peak'])
    known = r1[r1.det_ok]
    fd = os.path.join(WIDE, 'figures')
    os.makedirs(fd, exist_ok=True)
    rows, segs_all = [], []
    for r in c.itertuples():
        t0, t1 = r.scan_start - pd.Timedelta(hours=1), r.scan_end + pd.Timedelta(hours=1)
        names, E = load_env(r.volcano, t0, t1)
        if not names:
            continue
        stat, nval = network_stat(E)
        i0 = int((r.scan_start - t0).total_seconds())
        i1 = i0 + int((r.scan_end - r.scan_start).total_seconds())
        segs = segments(stat[i0:i1], r.scan_start)
        eq = comcat(r.volcano, r.scan_start, r.scan_end)
        for s in segs:
            s['eq'] = bool(((eq.t_lo <= s['start']) & (eq.t_hi >= s['start'])).any()) if len(eq) else False
            k = known[known.eventid.str.contains(r.volcano) & (r.source != 'idtest')]
            s['known'] = bool(((k.start - pd.Timedelta(seconds=120) <= s['start'])
                               & (k.start + pd.Timedelta(seconds=900) >= s['start'])).any())
        ok = sorted([s for s in segs if not s['eq'] and not s['known']], key=lambda s: -s['area'])
        top = ok[0] if ok else None
        cov = float(np.mean(nval[i0:i1] >= 3))
        rows.append(dict(eventid=r.eventid, volcano=r.volcano, n_seg=len(segs), n_eq=sum(s['eq'] for s in segs),
                         n_known=sum(s['known'] for s in segs), n_ok=len(ok), coverage=round(cov, 3),
                         start=top['start'] if top else pd.NaT, dur_s=top['dur_s'] if top else np.nan,
                         peak_snr=top['peak_snr'] if top else np.nan, area=top['area'] if top else np.nan,
                         second_area=ok[1]['area'] if len(ok) > 1 else 0.0,
                         dominance=round(top['area'] / ok[1]['area'], 2) if len(ok) > 1 else np.inf if top else np.nan))
        segs_all += [dict(eventid=r.eventid, **s) for s in segs]
        # figure: network statistic over the window, detections, the chosen one
        tt = (np.arange(len(stat)) - i0) / 3600
        fig, ax = plt.subplots(figsize=(13, 3.2))
        ax.plot(tt, 10 ** stat, 'k', lw=0.4)
        ax.axhline(ON_SNR, color='0.6', ls=':')
        for s in segs:
            x = (s['start'] - r.scan_start).total_seconds() / 3600
            col = 'C1' if s['eq'] else 'C2' if s['known'] else 'C0'
            ax.axvline(x, color=col, lw=0.8, alpha=0.7)
        if top:
            ax.axvline((top['start'] - r.scan_start).total_seconds() / 3600, color='C3', lw=1.6)
        ax.set_yscale('log')
        ax.set_xlabel(f'hours from {r.scan_start} UTC (search window {r.scan_start} .. {r.scan_end})')
        ax.set_title(f"{r.eventid} {r.name} D{r.d_size} {r.trigger} | {len(names)} sta | blue = detection, orange = "
                     f"earthquake, green = round-1 avalanche, red = chosen (dominance {rows[-1]['dominance']})", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fd, f'{r.eventid}.png'), dpi=90)
        plt.close(fig)
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d['shared'] = d.duplicated(['volcano', 'start'], keep=False) & d.start.notna()
    d.to_csv(os.path.join(WIDE, 'detections.csv'), index=False)
    pd.DataFrame(segs_all).to_csv(os.path.join(WIDE, 'segments.csv'), index=False)
    print(d[['eventid', 'n_seg', 'n_eq', 'n_ok', 'peak_snr', 'dur_s', 'dominance', 'shared']].to_string())


# ----------------------------------------------------------------------------------- fetch
OK_SNR = 2.5
# only timed candidates are located: the identification test (source idtest) found the timed
# round-1 avalanche as the largest detection in 2 of 5 one-day windows and 1 of 5 three-day windows
FETCH_RULES = ('Wes time', 'Wes remark', 'archive time')
ESEC_COLS = dict(type='snow avalanche', otherdataquality1to5=np.nan, locuncertKm=np.nan,
                 topLat=np.nan, topLon=np.nan, toeLat=np.nan, toeLon=np.nan)


def fetch(args):
    """Event windows for the accepted round-2 detections, then events.csv = round 1 + round 2."""
    from obspy import Stream, UTCDateTime, read
    from obspy.clients.fdsn import Client
    from pnwstore.mseed import WaveformClient
    c = pd.read_csv(os.path.join(WIDE, 'candidates.csv'))
    d = pd.read_csv(os.path.join(WIDE, 'detections.csv'), parse_dates=['start'])
    d = d[d.start.notna() & (d.peak_snr >= OK_SNR)].merge(c, on=['eventid', 'volcano'])
    d = d[d.window_rule.isin(FETCH_RULES)]
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    pnw, fdsn = WaveformClient(), Client('IRIS', timeout=600)
    for r in d.itertuples():
        p = os.path.join(OUT, 'waveforms', r.eventid, 'event.mseed')
        if os.path.exists(p):
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        t = UTCDateTime(r.start.to_pydatetime())
        near = sc[km(sc.lat, sc.lon, *SUMMITS[r.volcano]) <= RADIUS_KM]
        if t.year <= PNWSTORE_LAST_YEAR:
            st = Stream()
            for s in near.itertuples():
                try:
                    st += pnw.get_waveforms(network=s.net, station=s.sta, channel='?H?', starttime=t - PRE, endtime=t + POST)
                except Exception:  # noqa: BLE001
                    pass
        else:
            try:
                st = fdsn.get_waveforms_bulk([(s.net, s.sta, '*', '?H?', t - PRE, t + POST) for s in near.itertuples()])
            except Exception as ex:  # noqa: BLE001
                print('fetch fail', r.eventid, repr(ex)[:100], flush=True)
                continue
        if len(st):
            st.write(p, format='MSEED')
        print(r.eventid, len({tr.stats.station for tr in st}), 'stations', flush=True)

    # station coordinates for any station not yet in stations.csv
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    have = set(zip(sta.net, sta.sta))
    new = set()
    for p in glob.glob(os.path.join(OUT, 'waveforms', '*', 'event.mseed')):
        new |= {(tr.stats.network, tr.stats.station) for tr in read(p, headonly=True)} - have
    rows = []
    for net, s in sorted(new):
        try:
            x = fdsn.get_stations(network=net, station=s, level='station')[0][0]
            rows.append(dict(net=net, sta=s, lat=x.latitude, lon=x.longitude, elev_m=x.elevation))
        except Exception:  # noqa: BLE001
            m = sc[(sc.net == net) & (sc.sta == s)]
            if len(m):
                rows.append(dict(net=net, sta=s, lat=m.lat.iloc[0], lon=m.lon.iloc[0], elev_m=np.nan))
    pd.concat([sta, pd.DataFrame(rows)]).to_csv(os.path.join(OUT, 'stations.csv'), index=False)

    # events.csv: round-1 accepted (nwac_onset.py) + round-2 accepted, ESEC-style
    r1 = pd.read_csv(os.path.join(OUT, 'detections.csv'))
    r1 = r1[r1.det_ok].assign(round=1)
    r2 = d.assign(round=2, tier='C', det_peak_snr=d.peak_snr, det_dur_s=d.dur_s, search_start=d.scan_start,
                  search_end=d.scan_end)
    r2 = r2[[os.path.exists(os.path.join(OUT, 'waveforms', e, 'event.mseed')) for e in r2.eventid]]
    ev = pd.concat([r1, r2], ignore_index=True).assign(**ESEC_COLS)
    ev.to_csv(os.path.join(OUT, 'events.csv'), index=False)
    print(len(ev), 'events:', (ev['round'] == 1).sum(), 'round 1,', (ev['round'] == 2).sum(), 'round 2')


# ---------------------------------------------------------------------------------- idfig
def idfig(args):
    """Figure for the dashboard: three 72 h identification-test windows, every detection, the one
    chosen (largest area) and the known avalanche time."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = pd.read_csv(os.path.join(WIDE, 'candidates.csv'), parse_dates=['scan_start', 'scan_end', 'true_start'])
    d = pd.read_csv(os.path.join(WIDE, 'detections.csv'), parse_dates=['start'])
    sg = pd.read_csv(os.path.join(WIDE, 'segments.csv'), parse_dates=['start'])
    ids = ['nwac20240127_sthelens_idtest72', 'nwac20240117_hood_idtest72', 'nwac20250324_hood_idtest72']
    fig, axs = plt.subplots(len(ids), 1, figsize=(11, 2.3 * len(ids)), sharex=True)
    for ax, eid in zip(axs, ids):
        r = c.set_index('eventid').loc[eid]
        t0, t1 = r.scan_start - pd.Timedelta(hours=1), r.scan_end + pd.Timedelta(hours=1)
        names, E = load_env(r.volcano, t0, t1)
        stat, _ = network_stat(E)
        i0 = int((r.scan_start - t0).total_seconds())
        n = int((r.scan_end - r.scan_start).total_seconds())
        h = np.arange(n) / 3600
        ax.plot(h, 10 ** stat[i0:i0 + n], color='0.35', lw=0.4)
        ax.axhline(ON_SNR, color='0.6', ls=':', lw=0.8)
        g = sg[sg.eventid == eid]
        for q in g.itertuples():
            x = (q.start - r.scan_start).total_seconds() / 3600
            ax.axvline(x, color='#c2621b' if q.eq else '#2f62b8', lw=0.6, alpha=0.6)
        top = d.set_index('eventid').loc[eid, 'start']
        ax.axvline((top - r.scan_start).total_seconds() / 3600, color='#b3362c', lw=1.8, label='chosen: largest detection')
        ax.axvline((r.true_start - r.scan_start).total_seconds() / 3600, color='#2c7a3f', lw=1.8, ls='--',
                   label='known avalanche time')
        ax.set_yscale('log')
        ax.set_ylim(0.5, max(5, np.nanmax(10 ** stat[i0:i0 + n]) * 1.3))
        ax.set_ylabel('SNR')
        hit = abs((top - r.true_start).total_seconds()) <= 300
        ax.set_title(f"{VOLC_NAME[r.volcano]}, {r['name']} D{r.d_size:g}: {len(g)} detections in 72 h, "
                     f"{'largest is the avalanche' if hit else 'largest is another signal'}", fontsize=9, loc='left')
        ax.legend(loc='upper right', fontsize=7, frameon=False)
    axs[-1].set_xlabel('hours from the start of the 3-day window (local midnight, 2 days before the avalanche day); '
                       'blue = detection, orange = earthquake (ComCat)', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(WIDE, 'idtest_examples.png'), dpi=100)
    print('wrote', os.path.join(WIDE, 'idtest_examples.png'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['candidates', 'scan', 'detect', 'fetch', 'idfig'])
    ap.add_argument('--volcano', nargs='*')
    ap.add_argument('--source', nargs='*', help='scan only these candidate sources (api, archive)')
    ap.add_argument('--worker', type=int, default=0, help='scan every nworkers-th hour starting at this one')
    ap.add_argument('--nworkers', type=int, default=1)
    a = ap.parse_args()
    {'candidates': candidates, 'scan': scan, 'detect': detect, 'fetch': fetch, 'idfig': idfig}[a.step](a)
