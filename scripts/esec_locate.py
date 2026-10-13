"""ESEC location test: pick the ESEC event windows with the balanced v3 / v4 picker
(3-seed ensemble) and locate from first-arrival picks; compare with the ESEC location.

pick    every station in data/esec_loc/waveforms/<eventid>/event.mseed -> (3, n) ZNE at
        100 Hz (HH > BH > EH, 1/2 -> N/E, missing comps zero, gaps zero); P (and E for v4)
        averaged over seeds 0-2; v4 E veto 0.5; threshold = mean of the seeds' augmented-dev
        thresholds (data/qc/xvolc/summary.csv).  Per station keep the highest-P pick in
        ESEC start -60 .. +150 s.  Analyst picks: PNSN su picks of the su event whose first
        pick is within ESEC start -3 .. +5 min (same rule as esec_pnw_su_match.csv).
locate  grid search on a 2D surface grid (no topography): 50 x 50 km around the median
        position of the 4 earliest-picking stations, 0.25 km step; apparent velocity
        0.5-4.0 km/s; origin time = median residual; misfit = mean |residual| (L1).
        Outliers: drop the pick with the largest |residual| and relocate while it exceeds
        3 s (a station that did not record the event picks noise); events left with < 4
        consistent picks are not located. Station bootstrap (200 resamples) gives the location spread.

Out: data/esec_loc/{picks.csv, locations.csv}
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
SR = 100
PREF = ['HH', 'BH', 'EH']
SEARCH = (-60, 150)
MIN_STA = 4
MAX_RES = 3.0          # s; picks off by more are dropped one at a time (worst first)
SU_PICKS = os.path.expanduser('~/surface_events/data/events/su_picks.txt')


def km_xy(lat, lon, lat0, lon0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


def to_arrays(st, t0, n):
    """{(net, sta): (3, n) float32 ZNE} for one event stream, trace start aligned to t0."""
    out = {}
    for (net, sta) in sorted({(tr.stats.network, tr.stats.station) for tr in st}):
        s = st.select(network=net, station=sta)
        band = next((b for b in PREF if s.select(channel=b + '?')), None)
        if band is None:
            continue
        s = s.select(channel=band + '?').copy()
        s.merge(method=1, fill_value=0)
        x = np.zeros((3, n), np.float32)
        for tr in s:
            c = {'Z': 0, 'N': 1, '1': 1, 'E': 2, '2': 2}.get(tr.stats.channel[-1])
            if c is None:
                continue
            tr = tr.copy()
            tr.detrend('demean')
            if tr.stats.sampling_rate != SR:
                tr.resample(SR)
            i0 = int(round((tr.stats.starttime - t0) * SR))
            d = tr.data.astype(np.float32)
            a, b = max(i0, 0), min(i0 + len(d), n)
            if b > a:
                x[c, a:b] = d[a - i0:b - i0]
        if np.any(x[0]):
            out[(net, sta)] = x
    return out


def analyst_picks(events):
    sp = pd.read_csv(SU_PICKS, sep='|', skipinitialspace=True, dtype=str)
    sp.columns = [c.strip() for c in sp.columns]
    for c in sp.columns:
        sp[c] = sp[c].str.strip()
    sp['t'] = pd.to_datetime(sp.date, format='%Y/%m/%d %H:%M:%S', errors='coerce')
    first = sp.groupby('orid').t.min()
    rows = []
    for r in events.itertuples():
        m = first[(first >= r.start - pd.Timedelta('3min')) & (first <= r.start + pd.Timedelta('5min'))]
        for orid in m.index:
            p = sp[sp.orid == orid].sort_values('t').drop_duplicates('sta')
            for q in p.itertuples():
                rows.append(dict(eventid=r.eventid, method='analyst', net=q.net, sta=q.sta,
                                 t_rel=(q.t - r.start).total_seconds(), p=np.nan, orid=orid))
    return pd.DataFrame(rows)


def pick(args):
    import torch
    from obspy import read, UTCDateTime
    from surfcat.pick.evaluate import RUNS, clip_stitch, picks
    from surfcat.pick.model import SuSpecPicker
    from scipy.ndimage import maximum_filter1d

    summ = pd.read_csv(os.path.join(REPO, 'data/qc/xvolc/summary.csv')).set_index('run')
    models = {k: [SuSpecPicker.load(os.path.join(RUNS, f'{k}_s{s}', 'best')).to('cuda').eval() for s in range(3)]
              for k in ('a3', 'a4')}
    thr = {k: float(summ.loc[[f'{k}_s{s}' for s in range(3)], 'thr'].mean()) for k in models}
    print('thresholds', thr, flush=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])
    rows = []
    for r in ev.itertuples():
        p = os.path.join(OUT, 'waveforms', str(r.eventid), 'event.mseed')
        if not os.path.exists(p):
            continue
        t0 = UTCDateTime(r.start.to_pydatetime()) - 180
        n = 600 * SR
        X = to_arrays(read(p), t0, n)
        lo, hi = (180 + SEARCH[0]) * SR, (180 + SEARCH[1]) * SR
        for (net, sta), x in X.items():
            for k, ms in models.items():
                cls = (0, 2) if k == 'a4' else (0,)
                pe = np.mean([clip_stitch(m, x, 'cuda', classes=cls) for m in ms], axis=0)
                pr = pe[0]
                if k == 'a4':
                    pr = np.where(maximum_filter1d(pe[1], size=6 * SR + 1) >= 0.5, 0.0, pr)
                at = picks(pr, thr[k], 5 * SR)
                at = at[(at >= lo) & (at < hi)]
                if len(at):
                    j = at[np.argmax(pr[at])]
                    rows.append(dict(eventid=r.eventid, method=k, net=net, sta=sta, t_rel=j / SR - 180,
                                     p=round(float(pr[j]), 3), n_cand=len(at)))
        print(r.eventid, r.name, len(X), 'stations', flush=True)
    pk = pd.concat([pd.DataFrame(rows), analyst_picks(ev)], ignore_index=True)
    pk.to_csv(os.path.join(OUT, 'picks.csv'), index=False)
    print(pk.groupby('method').eventid.agg(['size', 'nunique']), flush=True)


def grid_locate(x, y, t, gx, gy, vels):
    """Best (x, y, v, t0, misfit) by L1 grid search; x, y, t per station."""
    d = np.sqrt((gx.ravel()[:, None] - x[None]) ** 2 + (gy.ravel()[:, None] - y[None]) ** 2)  # (G, S)
    best = (np.inf,)
    for v in vels:
        r = t[None] - d / v
        t0 = np.median(r, axis=1)
        mis = np.mean(np.abs(r - t0[:, None]), axis=1)
        i = int(np.argmin(mis))
        if mis[i] < best[0]:
            best = (mis[i], gx.ravel()[i], gy.ravel()[i], v, t0[i])
    return dict(misfit=best[0], x=best[1], y=best[2], v=best[3], t0=best[4])


def locate(args):
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    sta = pd.concat([sta, sc[~sc.set_index(['net', 'sta']).index.isin(sta.set_index(['net', 'sta']).index)]])
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv')).merge(sta[['net', 'sta', 'lat', 'lon']], on=['net', 'sta'])
    vels = np.round(np.arange(0.5, 4.01, 0.1), 2)
    rng = np.random.default_rng(0)
    rows = []
    for (eid, meth), g in pk.groupby(['eventid', 'method']):
        g = g.sort_values('t_rel')
        if len(g) < MIN_STA:
            continue
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude                    # only sets the km frame
        x, y = km_xy(g.lat.values, g.lon.values, lat0, lon0)
        t = g.t_rel.values
        cx, cy = np.median(x[:4]), np.median(y[:4])
        ax = np.arange(-25, 25.01, 0.25)
        gx, gy = np.meshgrid(cx + ax, cy + ax)
        n_in = len(g)
        while True:                                   # drop the worst pick while |residual| > MAX_RES
            b = grid_locate(x, y, t, gx, gy, vels)
            res = t - np.hypot(x - b['x'], y - b['y']) / b['v'] - b['t0']
            j = int(np.argmax(np.abs(res)))
            if abs(res[j]) <= MAX_RES or len(t) <= MIN_STA:
                break
            keep = np.arange(len(t)) != j
            x, y, t, g = x[keep], y[keep], t[keep], g[keep]
        if np.abs(res).max() > MAX_RES:
            continue
        bs = []
        for _ in range(args.boot):
            k = rng.choice(len(g), len(g), replace=True)
            if len(np.unique(k)) < MIN_STA:
                continue
            q = grid_locate(x[k], y[k], t[k], gx[::2, ::2], gy[::2, ::2], vels[::2])
            bs.append(np.hypot(q['x'] - b['x'], q['y'] - b['y']))
        lat = lat0 + b['y'] / 110.57
        lon = lon0 + b['x'] / (111.32 * np.cos(np.radians(lat0)))
        row = dict(eventid=eid, name=e['name'], start=e.start, type=e['type'], quality=e.otherdataquality1to5,
                   esec_unc_km=e.locuncertKm, method=meth, n_picks=n_in, n_sta=len(g), lat=lat, lon=lon, v_kms=b['v'],
                   t0_rel=b['t0'], misfit_s=b['misfit'], err_km=np.hypot(b['x'], b['y']),
                   boot_med_km=np.median(bs) if bs else np.nan, boot_90_km=np.percentile(bs, 90) if bs else np.nan,
                   on_edge=bool(abs(b['x'] - cx) >= 24.9 or abs(b['y'] - cy) >= 24.9))
        for end in ('top', 'toe'):
            la, lo = e[f'{end}Lat'], e[f'{end}Lon']
            if pd.notna(la):
                tx, ty = km_xy(la, lo, lat0, lon0)
                row[f'err_{end}_km'] = np.hypot(b['x'] - tx, b['y'] - ty)
        rows.append(row)
        print(eid, meth, len(g), f"{row['err_km']:.1f} km", flush=True)
    loc = pd.DataFrame(rows)
    loc.to_csv(os.path.join(OUT, 'locations.csv'), index=False)
    print(loc.groupby('method').err_km.describe().round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pick', 'locate'])
    ap.add_argument('--boot', type=int, default=200)
    a = ap.parse_args()
    {'pick': pick, 'locate': locate}[a.cmd](a)


if __name__ == '__main__':
    main()
