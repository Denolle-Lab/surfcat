"""Dashboard section #xloc (13 Oct): deploy balanced v3/v4, locate ESEC events from picks,
compare with env-loc and AmpLoc -> xloc_section.html (static HTML + inline data + JS).

Inputs: ~/surfcat/data/esec_loc/{events,stations,picks,picks_used,locations,enveloc,amploc}.csv
        and the event waveforms (record sections, Z 1-20 Hz, decimated, int8).
"""
import base64
import io
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.expanduser('~/surfcat')
H = os.path.dirname(os.path.abspath(__file__))
O = f'{R}/data/esec_loc'
sys.path.insert(0, f'{R}/scripts')
import esec_locate as L  # noqa: E402

ev = pd.read_csv(f'{O}/events.csv', parse_dates=['start']).set_index('eventid')
sta = pd.read_csv(f'{O}/stations.csv')
pk = pd.read_csv(f'{O}/picks.csv')
used = pd.read_csv(f'{O}/picks_used.csv')
loc = pd.read_csv(f'{O}/locations.csv')
loc = loc[loc.variant == '3d_assoc']
env = pd.read_csv(f'{O}/enveloc.csv')
amp = pd.read_csv(f'{O}/amploc.csv')


def km(lat0, lon0, lat, lon):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


# AmpLoc event location: the 6 Hz solution of the window with the largest amplitude
amp6 = amp[amp.freq == 6]
amp_best = amp6.loc[amp6.groupby('eventid').amplitude.idxmax()].set_index('eventid')

# ---- per-method error table --------------------------------------------------------------
rows = []
for m in ('a3', 'a4', 'analyst'):
    for r in loc[loc.method == m].itertuples():
        rows.append(dict(eventid=r.eventid, method=m, err=r.err_km))
for r in env.dropna(subset=['err_km']).itertuples():
    rows.append(dict(eventid=r.eventid, method='enveloc', err=r.err_km))
for eid, r in amp_best.iterrows():
    e = ev.loc[eid]
    x, y = km(e.latitude, e.longitude, r.latitude, r.longitude)
    rows.append(dict(eventid=eid, method='amploc', err=float(np.hypot(x, y))))
err = pd.DataFrame(rows)
err.to_csv(f'{O}/errors_all_methods.csv', index=False)
METH = ['a4', 'a3', 'analyst', 'enveloc', 'amploc']
LAB = {'a4': 'v4 picks', 'a3': 'v3 picks', 'analyst': 'analyst picks', 'enveloc': 'env-loc', 'amploc': 'AmpLoc'}
W = err.pivot_table(index='eventid', columns='method', values='err')


def stats(s):
    return dict(n=int(len(s)), med=round(float(s.median()), 2), p75=round(float(s.quantile(.75)), 2),
                w3=round(float((s <= 3).mean()), 3), w5=round(float((s <= 5).mean()), 3))


ST = {m: stats(err[err.method == m].err) for m in METH}
# paired: v4 vs each other method on the events both located
PAIR = {}
for m in METH:
    if m == 'a4':
        continue
    b = W[['a4', m]].dropna()
    PAIR[m] = dict(n=len(b), a4=round(float(b.a4.median()), 2), other=round(float(b[m].median()), 2),
                   a4_better=int((b.a4 < b[m]).sum()))
rain = W.loc[W.index.isin(amp_best.index)]
RAIN = {m: stats(rain[m].dropna()) for m in METH if rain[m].notna().any()}
CDF = {m: sorted(round(float(v), 2) for v in err[err.method == m].err) for m in METH}

# ---- per-event explorer payload -------------------------------------------------------------
from PIL import Image  # noqa: E402
from obspy import read, UTCDateTime  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

HALF = 14.0                                                  # km half-width of the map
EVS = []
for eid in sorted(set(err.eventid), key=lambda i: ev.loc[i].start):
    e = ev.loc[eid]
    lat0, lon0 = e.latitude, e.longitude
    # hillshade
    n = 220
    xs = np.linspace(-HALF, HALF, n)
    X, Y = np.meshgrid(xs, xs[::-1])
    la = lat0 + Y / 110.57
    lo = lon0 + X / (111.32 * np.cos(np.radians(lat0)))
    Z = L.elevation(la.ravel(), lo.ravel()).reshape(n, n)
    gy, gx = np.gradient(Z, 2 * HALF * 1000 / n)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)
    img = Image.fromarray((40 + 200 * hs).astype(np.uint8), 'L')
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=60)
    hill = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    zmin, zmax = float(Z.min()), float(Z.max())
    # stations that picked anything (any method) and lie on the map
    s_ev = pk[pk.eventid == eid][['net', 'sta']].drop_duplicates().merge(sta, on=['net', 'sta'])
    sx, sy = km(lat0, lon0, s_ev.lat, s_ev.lon)
    stations = []
    for (r, x, y) in zip(s_ev.itertuples(), sx, sy):
        d = {'sta': r.sta, 'x': round(float(x), 2), 'y': round(float(y), 2), 'p': {}, 'u': {}}
        for m in ('a3', 'a4', 'analyst'):
            q = pk[(pk.eventid == eid) & (pk.method == m) & (pk.sta == r.sta)]
            if len(q):
                d['p'][m] = [round(float(t), 2) for t in q.t_rel]
            u = used[(used.eventid == eid) & (used.method == m) & (used.sta == r.sta)]
            if len(u):
                d['u'][m] = round(float(u.t.iloc[0]), 2)
        stations.append(d)
    locs = {}
    for r in loc[loc.eventid == eid].itertuples():
        x, y = km(lat0, lon0, r.lat, r.lon)
        locs[r.method] = dict(x=round(float(x), 2), y=round(float(y), 2), err=round(r.err_km, 2), v=r.v_kms,
                              t0=round(r.t0_rel, 2), n=int(r.n_sta), boot=None if pd.isna(r.boot_med_km) else round(r.boot_med_km, 2))
    q = env[env.eventid == eid]
    if len(q) and q.err_km.notna().iloc[0]:
        x, y = km(lat0, lon0, q.lat.iloc[0], q.lon.iloc[0])
        locs['enveloc'] = dict(x=round(float(x), 2), y=round(float(y), 2), err=round(float(q.err_km.iloc[0]), 2), n=int(q.n_traces.iloc[0]))
    traj = []
    if eid in amp_best.index:
        b = amp_best.loc[eid]
        x, y = km(lat0, lon0, b.latitude, b.longitude)
        locs['amploc'] = dict(x=round(float(x), 2), y=round(float(y), 2), err=round(float(np.hypot(x, y)), 2), n=int(b.n_sta))
        for r in amp6[amp6.eventid == eid].sort_values('win').itertuples():
            x, y = km(lat0, lon0, r.latitude, r.longitude)
            t0w = (pd.Timestamp(r.start_time) - pd.Timestamp(e.start)).total_seconds()   # window = [t0w, t0w + 15 s)
            traj.append(dict(w=int(r.win), t0=round(float(t0w), 1), x=round(float(x), 2), y=round(float(y), 2), a=float(r.amplitude), n=int(r.n_sta), r2=round(float(r.residual), 2)))
    ends = {}
    for end in ('top', 'toe'):
        if pd.notna(e[f'{end}Lat']):
            x, y = km(lat0, lon0, e[f'{end}Lat'], e[f'{end}Lon'])
            ends[end] = [round(float(x), 2), round(float(y), 2)]
    # record section: Z 1-20 Hz, -10..+50 s around the v4 (else v3/analyst) origin, 10 Hz, int8
    ref = next((locs[m] for m in ('a4', 'a3', 'analyst') if m in locs), None)
    rec = []
    if ref is not None:
        st = read(f'{O}/waveforms/{eid}/event.mseed')
        tref = UTCDateTime(e.start.to_pydatetime())
        t0w = ref['t0'] - 10
        for d in sorted(stations, key=lambda s: np.hypot(s['x'] - ref['x'], s['y'] - ref['y'])):
            tr = st.select(station=d['sta'], channel='??Z')
            if not len(tr):
                continue
            tr = tr[0].copy()
            tr.detrend('demean')
            fs = tr.stats.sampling_rate
            yv = sosfiltfilt(butter(4, [1, min(20, 0.45 * fs)], 'bandpass', fs=fs, output='sos'), tr.data.astype(float))
            tt = tr.times() + (tr.stats.starttime - tref)
            grid = t0w + np.arange(600) / 10
            seg = np.interp(grid, tt, yv, left=0, right=0)
            # max |y| in each 0.1 s bin keeps the burst visible after decimation
            hi = np.array([np.abs(yv[(tt >= g) & (tt < g + 0.1)]).max() if ((tt >= g) & (tt < g + 0.1)).any() else 0 for g in grid])
            sgn = np.sign(seg)
            v = sgn * hi
            v = np.clip(np.round(127 * v / (np.abs(v).max() + 1e-12)), -127, 127).astype(np.int8)
            rec.append(dict(sta=d['sta'], b64=base64.b64encode(v.tobytes()).decode()))
        rec = dict(t0=round(float(t0w), 2), hz=10, tr=rec)
    EVS.append(dict(id=int(eid), name=e['name'], date=str(e.start)[:19], type=e['type'], unc=float(e.locuncertKm),
                    q=int(e.otherdataquality1to5), half=HALF, hill=hill, z=[round(zmin), round(zmax)], ends=ends,
                    sta=stations, loc=locs, traj=traj, rec=rec))
    print('event', eid, len(stations), list(locs), flush=True)

D = dict(stats=ST, pair=PAIR, rain=RAIN, cdf=CDF, lab=LAB, ev=EVS,
         n_ev=int(len(ev)), n_rain=int(len(amp_best)))
open(f'{H}/xloc.json', 'w').write(json.dumps(D, separators=(',', ':')))
print('json bytes', os.path.getsize(f'{H}/xloc.json'))
print(json.dumps(dict(stats=ST, pair=PAIR, rain=RAIN), indent=1))
