"""ESEC location test: pick the ESEC event windows with the balanced v3 / v4 picker
(3-seed ensemble) and locate from first-arrival picks; compare with the ESEC location.

pick    every station in data/esec_loc/waveforms/<eventid>/event.mseed -> (3, n) ZNE at
        100 Hz (HH > BH > EH, 1/2 -> N/E, missing comps zero, gaps zero); P (and E for v4)
        averaged over seeds 0-2; v4 E veto 0.5; threshold = mean of the seeds' augmented-dev
        thresholds (data/qc/xvolc/summary.csv).  Per station keep the highest-P pick in
        ESEC start -60 .. +150 s.  Analyst picks: PNSN su picks of the su event whose first
        pick is within ESEC start -3 .. +5 min (same rule as esec_pnw_su_match.csv).
locate  grid search over the surface: 50 x 50 km around the median position of the 4
        earliest-picking stations, 0.25 km step; only stations within 20 km of that point;
        apparent velocity 1.5-3.5 km/s (both chosen on these events, 13 Oct: the free
        0.5-4 km/s / all-station version had a long tail, see the commit message); origin
        time = median residual; misfit = mean |residual| (L1). Three variants:
          2d_best   flat, best-P pick per station
          3d_best   source on the DEM surface, station elevation, 3D distance
          3d_assoc  as 3d_best, then per station the candidate pick closest to the
                    predicted time (within 3 s), relocated until stable
        Outliers: drop the pick with the largest |residual| and relocate while it exceeds
        3 s (a station that did not record the event picks noise); fewer than 4
        consistent picks -> not located. Station bootstrap (200) on 3d_assoc.
        DEM: AWS terrarium tiles, zoom 11, cached in data/esec_loc/dem_tiles.
figures one PNG per event: hillshade map with stations, ESEC location/top/toe and the
        3d_assoc locations; record section with every candidate pick.

Out: data/esec_loc/{picks.csv, locations.csv, picks_used.csv, figures/}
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
MAX_DIST = 20.0         # km from the median of the 4 earliest-picking stations
VELS = np.round(np.arange(1.5, 3.51, 0.1), 2)   # apparent velocity range, km/s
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
                                 t_rel=(q.t - r.start).total_seconds(), p=np.nan, orid=orid, best=True))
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
                if len(at):                           # every candidate; best = highest P
                    jb = at[np.argmax(pr[at])]
                    for j in at:
                        rows.append(dict(eventid=r.eventid, method=k, net=net, sta=sta, t_rel=j / SR - 180,
                                         p=round(float(pr[j]), 3), n_cand=len(at), best=bool(j == jb)))
        print(r.eventid, r.name, len(X), 'stations', flush=True)
    pk = pd.concat([pd.DataFrame(rows), analyst_picks(ev)], ignore_index=True)
    pk.to_csv(os.path.join(OUT, 'picks.csv'), index=False)
    print(pk.groupby('method').eventid.agg(['size', 'nunique']), flush=True)


DEM_Z = 11                                     # terrarium tiles, ~50 m at 47 N
DEM_URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'
_TILES = {}


def _tile(x, y):
    """Elevation (256, 256) m of one terrarium tile, cached in data/esec_loc/dem_tiles."""
    if (x, y) not in _TILES:
        import urllib.request
        from PIL import Image
        d = os.path.join(OUT, 'dem_tiles')
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, f'{DEM_Z}_{x}_{y}.png')
        if not os.path.exists(f):
            urllib.request.urlretrieve(DEM_URL.format(z=DEM_Z, x=x, y=y), f)
        a = np.asarray(Image.open(f).convert('RGB')).astype(np.float64)
        _TILES[(x, y)] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    return _TILES[(x, y)]


def elevation(lat, lon):
    """DEM elevation (m), nearest pixel, for arrays of lat/lon."""
    lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
    n = 2 ** DEM_Z
    fx = (lon + 180) / 360 * n * 256
    fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n * 256
    px, py = fx.astype(int), fy.astype(int)
    out = np.empty(lat.shape)
    for (tx, ty) in set(zip((px // 256).ravel(), (py // 256).ravel())):
        k = (px // 256 == tx) & (py // 256 == ty)
        out[k] = _tile(tx, ty)[py[k] % 256, px[k] % 256]
    return out


def grid_locate(x, y, z, t, gx, gy, gz, vels):
    """Best (x, y, v, t0, misfit) by L1 grid search; x, y, z (km) and t (s) per station."""
    d = np.sqrt((gx[:, None] - x[None]) ** 2 + (gy[:, None] - y[None]) ** 2 + (gz[:, None] - z[None]) ** 2)
    best = (np.inf,)
    for v in vels:
        r = t[None] - d / v
        t0 = np.median(r, axis=1)
        mis = np.mean(np.abs(r - t0[:, None]), axis=1)
        i = int(np.argmin(mis))
        if mis[i] < best[0]:
            best = (mis[i], i, v, t0[i])
    return dict(misfit=best[0], i=best[1], x=gx[best[1]], y=gy[best[1]], z=gz[best[1]], v=best[2], t0=best[3])


def robust(st, G, vels, log=None):
    """Locate, dropping the worst pick while its |residual| > MAX_RES. st: DataFrame x,y,z,t.
    log: optional list; each location attempt is appended (picks, solution, dropped station)."""
    while True:
        b = grid_locate(st.x.values, st.y.values, st.z.values, st.t.values, *G, vels)
        res = st.t.values - np.sqrt((st.x - b['x']) ** 2 + (st.y - b['y']) ** 2 + (st.z - b['z']) ** 2).values / b['v'] - b['t0']
        j = int(np.argmax(np.abs(res)))
        done = abs(res[j]) <= MAX_RES or len(st) <= MIN_STA
        if log is not None:
            log.append(dict(st=st.assign(res=res), b=b, drop=None if done else st.sta.iloc[j]))
        if done:
            return b, st.assign(res=res)
        st = st.drop(st.index[j])


def associate(cand, G, vels, log=None):
    """Start from the best-P pick per station; then, given the solution, take at every station
    the candidate closest to the predicted time (if within MAX_RES) and relocate, until stable."""
    st = cand[cand.best].drop_duplicates('sta')
    b, st = robust(st, G, vels, log)
    for _ in range(5):
        pred = b['t0'] + np.sqrt((cand.x - b['x']) ** 2 + (cand.y - b['y']) ** 2 + (cand.z - b['z']) ** 2) / b['v']
        c = cand.assign(dev=(cand.t - pred).abs())
        c = c[c.dev <= MAX_RES].sort_values('dev').drop_duplicates('sta')
        if len(c) < MIN_STA or set(zip(c.sta, c.t)) == set(zip(st.sta, st.t)):
            break
        b, st = robust(c.drop(columns='dev'), G, vels, log)
    return b, st


def locate(args):
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    sta = pd.concat([sta, sc[~sc.set_index(['net', 'sta']).index.isin(sta.set_index(['net', 'sta']).index)]])
    miss = sta.elev_m.isna()
    sta.loc[miss, 'elev_m'] = elevation(sta.lat[miss].values, sta.lon[miss].values)
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv')).merge(sta[['net', 'sta', 'lat', 'lon', 'elev_m']], on=['net', 'sta'])
    vels = VELS
    rng = np.random.default_rng(0)
    rows, used = [], []
    ax = np.arange(-25, 25.01, 0.25)
    for (eid, meth), g in pk.groupby(['eventid', 'method']):
        if g.sta.nunique() < MIN_STA:
            continue
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude                    # only sets the km frame
        x, y = km_xy(g.lat.values, g.lon.values, lat0, lon0)
        g = g.assign(x=x, y=y, z=g.elev_m.values / 1000, t=g.t_rel.values)
        first = g[g.best].sort_values('t').head(4)
        cx, cy = first.x.median(), first.y.median()
        g = g[np.hypot(g.x - cx, g.y - cy) <= MAX_DIST]
        if g.sta.nunique() < MIN_STA:
            continue
        gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
        glat = lat0 + gy / 110.57
        glon = lon0 + gx / (111.32 * np.cos(np.radians(lat0)))
        gz = elevation(glat, glon) / 1000
        variants = {'2d_best': (g[g.best], (gx, gy, np.zeros_like(gz)), False),
                    '3d_best': (g[g.best], (gx, gy, gz), False),
                    '3d_assoc': (g, (gx, gy, gz), True)}
        for var, (cand, G, assoc) in variants.items():
            if args.variants and var not in args.variants:
                continue
            cz = cand if var != '2d_best' else cand.assign(z=0.0)
            b, st = associate(cz, G, vels) if assoc else robust(cz.drop_duplicates('sta'), G, vels)
            if len(st) < MIN_STA or np.abs(st.res).max() > MAX_RES:
                continue
            bs = []
            if var == '3d_assoc':
                sub = tuple(a.reshape(len(ax), len(ax))[::2, ::2].ravel() for a in G)
                for _ in range(args.boot):
                    k = rng.choice(len(st), len(st), replace=True)
                    if len(np.unique(k)) < MIN_STA:
                        continue
                    q = grid_locate(st.x.values[k], st.y.values[k], st.z.values[k], st.t.values[k], *sub, vels[::2])
                    bs.append(np.hypot(q['x'] - b['x'], q['y'] - b['y']))
                used.append(st.assign(eventid=eid, method=meth)[['eventid', 'method', 'net', 'sta', 't', 'res', 'p']])
            row = dict(eventid=eid, name=e['name'], start=e.start, type=e['type'], quality=e.otherdataquality1to5,
                       esec_unc_km=e.locuncertKm, method=meth, variant=var, n_sta_picked=g.sta.nunique(), n_sta=len(st),
                       lat=lat0 + b['y'] / 110.57, lon=lon0 + b['x'] / (111.32 * np.cos(np.radians(lat0))),
                       elev_km=b['z'], v_kms=b['v'], t0_rel=b['t0'], misfit_s=b['misfit'], err_km=np.hypot(b['x'], b['y']),
                       boot_med_km=np.median(bs) if bs else np.nan, boot_90_km=np.percentile(bs, 90) if bs else np.nan,
                       on_edge=bool(abs(b['x'] - cx) >= 24.9 or abs(b['y'] - cy) >= 24.9))
            for end in ('top', 'toe'):
                la, lo = e[f'{end}Lat'], e[f'{end}Lon']
                if pd.notna(la):
                    tx, ty = km_xy(la, lo, lat0, lon0)
                    row[f'err_{end}_km'] = np.hypot(b['x'] - tx, b['y'] - ty)
            rows.append(row)
        print(eid, meth, flush=True)
    loc = pd.DataFrame(rows)
    loc.to_csv(os.path.join(OUT, f'locations{args.suffix}.csv'), index=False)
    pd.concat(used).to_csv(os.path.join(OUT, f'picks_used{args.suffix}.csv'), index=False)
    print(loc.groupby(['variant', 'method']).err_km.describe().round(2).to_string())


def figures(args):
    """One figure per located event: map (hillshade, stations, ESEC, locations) + record section."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy import read, UTCDateTime
    from scipy.signal import butter, sosfiltfilt
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    loc = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    loc = loc[loc.variant == '3d_assoc']
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv'))
    used = pd.read_csv(os.path.join(OUT, 'picks_used.csv'))
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    fd = os.path.join(OUT, 'figures')
    os.makedirs(fd, exist_ok=True)
    col = {'a3': 'tab:blue', 'a4': 'tab:red', 'analyst': 'k'}
    for eid, L in loc.groupby('eventid'):
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude
        worst = L.err_km.max()
        fig, (am, ar) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw=dict(width_ratios=[1, 1.25]))
        # map
        h = 30
        ext = (lon0 - h / (111.32 * np.cos(np.radians(lat0))), lon0 + h / (111.32 * np.cos(np.radians(lat0))),
               lat0 - h / 110.57, lat0 + h / 110.57)
        LO, LA = np.meshgrid(np.linspace(ext[0], ext[1], 300), np.linspace(ext[3], ext[2], 300))
        Z = elevation(LA.ravel(), LO.ravel()).reshape(LA.shape)
        gy_, gx_ = np.gradient(Z)
        am.imshow(np.clip(0.5 + (gx_ - gy_) / 120, 0, 1), extent=ext, cmap='gray', aspect='auto', alpha=0.6)
        am.contour(LO, LA, Z, levels=np.arange(0, 4500, 500), colors='sienna', linewidths=0.4, alpha=0.6)
        es = sta.set_index(['net', 'sta'])
        picked = pk[(pk.eventid == eid)].drop_duplicates(['net', 'sta'])
        p = os.path.join(OUT, 'waveforms', str(eid), 'event.mseed')
        st = read(p)
        # every station with data, picked or not (grey = data but no pick by any method)
        allsta = sorted({(tr.stats.network, tr.stats.station) for tr in st if tr.stats.channel.endswith('Z')} & set(es.index))
        npk = set(zip(picked.net, picked.sta))
        for n, s_ in allsta:
            if (n, s_) not in npk:
                s = es.loc[(n, s_)]
                am.plot(s.lon, s.lat, '^', ms=6, mfc='0.7', mec='0.4', clip_on=True)
                am.text(s.lon, s.lat, ' ' + s_, fontsize=6, color='0.4', clip_on=True)
        for r in picked.itertuples():
            if (r.net, r.sta) in es.index:
                s = es.loc[(r.net, r.sta)]
                u = ((used.eventid == eid) & (used.sta == r.sta)).any()
                am.plot(s.lon, s.lat, '^', ms=7, mfc='tab:green' if u else 'w', mec='k')
                am.text(s.lon, s.lat, ' ' + r.sta, fontsize=6, clip_on=True)
        am.plot(lon0, lat0, '*', ms=16, color='gold', mec='k', label='ESEC')
        th = np.linspace(0, 2 * np.pi, 100)
        u_ = max(e.locuncertKm, 0.05)
        am.plot(lon0 + u_ * np.cos(th) / (111.32 * np.cos(np.radians(lat0))), lat0 + u_ * np.sin(th) / 110.57, color='gold')
        for end, mk in (('top', 'P'), ('toe', 'X')):
            if pd.notna(e[f'{end}Lat']):
                am.plot(e[f'{end}Lon'], e[f'{end}Lat'], mk, color='gold', mec='k', ms=9, label=f'ESEC {end}')
        for r in L.itertuples():
            am.plot(r.lon, r.lat, 'o', ms=9, mfc=col[r.method], mec='w',
                    label=f'{r.method}: {r.err_km:.1f} km ({r.n_sta} sta, v {r.v_kms:.1f})')
        am.set_xlim(ext[:2]); am.set_ylim(ext[2:])
        am.legend(fontsize=7, loc='lower left')
        am.set_title('green = pick used, white = picked but dropped, grey = data but no pick', fontsize=8)
        am.tick_params(labelsize=7)
        # record section, sorted by distance to the ESEC location
        tref = UTCDateTime(e.start.to_pydatetime())
        ids = [list(k) for k in allsta]
        dist = {s: np.hypot(*km_xy(es.loc[(n, s)].lat, es.loc[(n, s)].lon, lat0, lon0)) for n, s in ids if (n, s) in es.index}
        order = sorted(dist, key=dist.get)
        ref = L.set_index('method').reindex(['a4', 'a3', 'analyst']).dropna(subset=['err_km']).iloc[0]
        tw = (ref.t0_rel - 15, ref.t0_rel + 45)
        for k, s in enumerate(order):
            tr = st.select(station=s, channel='??Z')
            if not len(tr):
                continue
            tr = tr[0].copy()
            tr.detrend('demean')
            tr.trim(tref + tw[0], tref + tw[1])
            if tr.stats.npts < 10:
                ar.text(tw[1] + 0.5, k, f'{s} {dist[s]:.1f} km (no data in window)', fontsize=7, va='center', color='tab:orange')
                continue
            y = sosfiltfilt(butter(4, [1, min(20, 0.45 * tr.stats.sampling_rate)], 'bandpass', fs=tr.stats.sampling_rate, output='sos'), tr.data.astype(float))
            tt = tr.times() + (tr.stats.starttime - tref)
            ar.plot(tt, k + 0.45 * y / (np.abs(y).max() + 1e-12), 'k', lw=0.4)
            for m, c in col.items():
                q = pk[(pk.eventid == eid) & (pk.method == m) & (pk.sta == s)]
                uu = used[(used.eventid == eid) & (used.method == m) & (used.sta == s)]
                for r in q.itertuples():
                    if tw[0] <= r.t_rel <= tw[1]:
                        ar.plot([r.t_rel] * 2, [k - .45, k + .45], color=c, lw=2 if r.t_rel in uu.t.values else 0.8,
                                ls='-' if r.t_rel in uu.t.values else ':')
            ar.text(tw[1] + 0.5, k, f'{s} {dist[s]:.1f} km', fontsize=7, va='center',
                    color='k' if any(sp == s for _, sp in npk) else '0.5')
        ar.set_xlim(*tw)
        ar.set_yticks([])
        ar.set_xlabel('s from ESEC start (Z 1-20 Hz); thick = pick used, dotted = candidate not used', fontsize=8)
        ar.set_title('blue a3 · red a4 · black analyst; all stations with Z data, ordered by distance to ESEC (grey label = no pick)', fontsize=8)
        fig.suptitle(f"ESEC {eid}: {e['name']}  {e.start}  {e['type']}  (ESEC unc {e.locuncertKm} km, quality {e.otherdataquality1to5})",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(fd, f'{worst:05.1f}km_esec{eid}.png'), dpi=90)
        plt.close(fig)
        print('fig', eid, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pick', 'locate', 'figures'])
    ap.add_argument('--boot', type=int, default=200)
    ap.add_argument('--max-res', type=float, default=MAX_RES,
                    help='s; outlier cut and association window (sweep: data/esec_loc/maxres_sweep)')
    ap.add_argument('--variants', nargs='*', default=None, help='locate only these variants')
    ap.add_argument('--suffix', default='', help='output files locations<suffix>.csv, picks_used<suffix>.csv')
    a = ap.parse_args()
    globals()['MAX_RES'] = a.max_res
    {'pick': pick, 'locate': locate, 'figures': figures}[a.cmd](a)


if __name__ == '__main__':
    main()
