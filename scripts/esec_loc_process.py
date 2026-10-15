"""Intermediate steps of each location method on a few ESEC events, for the dashboard
section that explains how a location is computed (#xproc). Nothing here changes a location:
every step re-runs the code used for data/esec_loc/{locations,enveloc,amploc}.csv and checks
that it lands where that run did.

pick   (env seisbench-310, GPU) v4 ensemble P and E probability per station, the candidate
       picks, every attempt of the outlier loop (esec_locate.robust/associate), the misfit
       surface (L1, minimised over apparent velocity) on the map frame and misfit vs velocity.
env    (env enveloc) 1-8 Hz traces and smoothed envelopes, the station-pair envelope
       cross-correlations (observed lag, correlation, weight, lag predicted at the solution)
       and XCOR's misfit grid (minimum over depth).
amp    (any env) AmpLoc's corrected 6 Hz station amplitudes per 15 s window from the isolated
       database (amp_method_id 140), 5-7 Hz traces, and the LS misfit 1 - R^2 of
       ln A + B r = c + s ln r (B = pi f / (Q beta), Q 200, beta 3.5) over the map frame.

    ~/miniconda3/envs/seisbench-310/bin/python scripts/esec_loc_process.py pick
    ~/miniconda3/envs/enveloc/bin/python scripts/esec_loc_process.py env
    python scripts/esec_loc_process.py amp
Out: data/esec_loc/process/<eventid>_{pick,env,amp}.json
"""
import argparse
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
PROC = os.path.join(OUT, 'process')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
EVENTS = [177, 176]          # Liberty Cap rock/ice fall (all methods agree), Carbon Glacier snow avalanche (picks fail)
HALF, STEP = 14.0, 0.25      # map frame: km half-width around the ESEC location, grid step
T0, T1, HZ = -30.0, 120.0, 10  # display window, s from ESEC start, samples per s


def km_xy(lat, lon, lat0, lon0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


def frame(lat0, lon0):
    ax = np.arange(-HALF, HALF + 1e-9, STEP)
    gx, gy = [a.ravel() for a in np.meshgrid(ax, ax[::-1])]   # row 0 = north
    return ax, gx, gy, lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))


def q8(v, lo=None, hi=None):
    """Quantise to 0..255; NaN (outside a trace) -> lo."""
    v = np.asarray(v, float)
    lo = np.nanmin(v) if lo is None else lo
    hi = np.nanmax(v) if hi is None else hi
    return np.clip(np.round(255 * (np.nan_to_num(v, nan=lo) - lo) / max(hi - lo, 1e-12)), 0, 255).astype(np.uint8)


def b64(a):
    import base64
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def binned(t, y, mode='absmax'):
    """Signed peak (or mean) of y in each 1/HZ bin of the display window."""
    g = T0 + np.arange(int((T1 - T0) * HZ)) / HZ
    i = np.floor((t - T0) * HZ).astype(int)
    k = (i >= 0) & (i < len(g))
    out = np.zeros(len(g))
    if mode == 'absmax':
        a = np.zeros(len(g))
        np.maximum.at(a, i[k], np.abs(y[k]))
        s = np.sign(np.interp(g, t, y, left=0, right=0))
        out = np.where(s == 0, 1, s) * a
    else:
        out = np.interp(g, t, y, left=np.nan, right=np.nan)
    return out


def i8(v):
    v = np.nan_to_num(np.asarray(v, float))
    return np.clip(np.round(127 * v / (np.abs(v).max() + 1e-12)), -127, 127).astype(np.int8)


def events():
    return pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')


def dump(eid, part, d):
    os.makedirs(PROC, exist_ok=True)
    p = os.path.join(PROC, f'{eid}_{part}.json')
    json.dump(d, open(p, 'w'), separators=(',', ':'))
    print(p, os.path.getsize(p), 'bytes', flush=True)


# ------------------------------------------------------------------------------------- pick
def pick(args):
    import torch  # noqa: F401
    from obspy import read, UTCDateTime
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import butter, sosfiltfilt
    from surfcat.pick.evaluate import RUNS, clip_stitch
    from surfcat.pick.model import SuSpecPicker
    import esec_locate as L

    ev = events()
    summ = pd.read_csv(os.path.join(REPO, 'data/qc/xvolc/summary.csv')).set_index('run')
    ms = [SuSpecPicker.load(os.path.join(RUNS, f'a4_s{s}', 'best')).to('cuda').eval() for s in range(3)]
    thr = float(summ.loc[[f'a4_s{s}' for s in range(3)], 'thr'].mean())
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    sc = pd.read_csv(os.path.join(REPO, 'data/qc/station_coords.csv'))
    sta = pd.concat([sta, sc[~sc.set_index(['net', 'sta']).index.isin(sta.set_index(['net', 'sta']).index)]])
    miss = sta.elev_m.isna()
    sta.loc[miss, 'elev_m'] = L.elevation(sta.lat[miss].values, sta.lon[miss].values)
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv'))
    loc = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    for eid in args.events:
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude
        tref = UTCDateTime(e.start.to_pydatetime())
        st = read(os.path.join(OUT, 'waveforms', str(eid), 'event.mseed'))
        X = L.to_arrays(st, tref - 180, 600 * L.SR)
        traces = []
        for (net, s), x in X.items():
            pe = np.mean([clip_stitch(m, x, 'cuda', classes=(0, 2)) for m in ms], axis=0)
            veto = maximum_filter1d(pe[1], size=6 * L.SR + 1) >= 0.5
            t = np.arange(x.shape[1]) / L.SR - 180
            z = sosfiltfilt(butter(4, [1, 20], 'bandpass', fs=L.SR, output='sos'), x[0].astype(float))
            traces.append(dict(net=net, sta=s, wf=b64(i8(binned(t, z))),
                               p=b64(q8(binned(t, pe[0], 'mean'), 0, 1)), e=b64(q8(binned(t, pe[1], 'mean'), 0, 1)),
                               veto=b64(np.packbits(binned(t, veto.astype(float), 'mean') > 0.5))))
        # locate exactly as esec_locate.locate (3d_assoc), logging every attempt
        g = pk[(pk.eventid == eid) & (pk.method == 'a4')].merge(sta[['net', 'sta', 'lat', 'lon', 'elev_m']], on=['net', 'sta'])
        x, y = km_xy(g.lat.values, g.lon.values, lat0, lon0)
        g = g.assign(x=x, y=y, z=g.elev_m.values / 1000, t=g.t_rel.values)
        first = g[g.best].sort_values('t').head(4)
        cx, cy = first.x.median(), first.y.median()
        g_all = g.copy()
        g = g[np.hypot(g.x - cx, g.y - cy) <= L.MAX_DIST]
        ax = np.arange(-25, 25.01, 0.25)
        gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
        gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))) / 1000
        log = []
        b, used = L.associate(g, (gx, gy, gz), L.VELS, log)
        ref = loc[(loc.eventid == eid) & (loc.method == 'a4') & (loc.variant == '3d_assoc')].iloc[0]
        assert abs(b['t0'] - ref.t0_rel) < 1e-6 and abs(b['v'] - ref.v_kms) < 1e-6, (b, ref)
        steps = [dict(sta=list(a['st'].sta), t=[round(float(v), 2) for v in a['st'].t], res=[round(float(v), 2) for v in a['st'].res],
                      x=round(float(a['b']['x']), 2), y=round(float(a['b']['y']), 2), v=float(a['b']['v']), t0=round(float(a['b']['t0']), 2),
                      mis=round(float(a['b']['misfit']), 3), drop=a['drop']) for a in log]
        # misfit surfaces on the map frame: first attempt (all best picks) and final
        fax, fx, fy, fla, flo = frame(lat0, lon0)
        fz = L.elevation(fla, flo) / 1000

        def surface(p):
            d = np.sqrt((fx[:, None] - p.x.values[None]) ** 2 + (fy[:, None] - p.y.values[None]) ** 2 + (fz[:, None] - p.z.values[None]) ** 2)
            best = np.full(len(fx), np.inf)
            curve = []
            for v in L.VELS:
                r = p.t.values[None] - d / v
                m = np.mean(np.abs(r - np.median(r, axis=1)[:, None]), axis=1)
                best = np.minimum(best, m)
                curve.append([float(v), round(float(m.min()), 3)])
            return best, curve
        p0 = log[0]['st']
        s0, _ = surface(p0)
        s1, curve = surface(used)
        hi = float(np.percentile(np.concatenate([s0, s1]), 98))
        cand = [dict(sta=r.sta, t=round(float(r.t_rel), 2), p=round(float(r.p), 3), best=bool(r.best),
                     far=bool(np.hypot(r.x - cx, r.y - cy) > L.MAX_DIST)) for r in g_all.itertuples()]
        sx, sy = km_xy(sta.lat.values, sta.lon.values, lat0, lon0)
        dump(eid, 'pick', dict(thr=round(thr, 3), t0=T0, hz=HZ, traces=traces, cand=cand, steps=steps,
                               centre=[round(float(cx), 2), round(float(cy), 2)], maxd=L.MAX_DIST, maxres=L.MAX_RES,
                               vels=[float(L.VELS[0]), float(L.VELS[-1])],
                               sxy={r.sta: [round(float(a), 2), round(float(c), 2), round(float(r.elev_m) / 1000, 3)]
                                    for r, a, c in zip(sta.itertuples(), sx, sy) if r.sta in set(g_all.sta)},
                               grid=dict(half=HALF, step=STEP, n=len(fax), hi=round(hi, 3),
                                         first=b64(q8(s0, 0, hi)), final=b64(q8(s1, 0, hi)),
                                         zlo=round(float(fz.min()), 3), zhi=round(float(fz.max()), 3), z=b64(q8(fz, float(fz.min()), float(fz.max())))),
                               curve=curve))


# -------------------------------------------------------------------------------------- env
def env(args):
    import contextlib
    import io
    from enveloc import xcorr_utils
    from enveloc.core import XCOR
    from obspy import UTCDateTime
    import esec_enveloc as E

    ev = events()
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv')).set_index(['net', 'sta'])
    ref = pd.read_csv(os.path.join(OUT, 'enveloc.csv')).set_index('eventid')
    for eid in args.events:
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude
        r = next(ev.loc[[eid]].reset_index().itertuples())
        f, en = E.envelopes(r, sta)
        with contextlib.redirect_stdout(io.StringIO()):
            xc = XCOR(en, plot=False, interact=False)
            loc = xc.locate()
        assert abs(loc.latitude - ref.loc[eid, 'lat']) < 1e-6 and abs(loc.longitude - ref.loc[eid, 'lon']) < 1e-6
        # the same correlation XC_locate runs (slice, demean, initial_correlation)
        s = xc.traces.slice(xc.traces[0].stats.starttime, xc.traces[0].stats.endtime, nearest_sample=True)
        s.detrend('demean')
        CC = xcorr_utils.initial_correlation(xc, s)
        st = CC['st']
        fs = st[0].stats.sampling_rate
        shape = xc._grid['LON'].shape
        mis = np.reshape(xc.misfit, shape, order='F')
        kbest = np.unravel_index(np.argmin(mis), shape)
        lag = CC['LAG'].flatten()[CC['ii']]
        chat = CC['maxC'].flatten()[CC['ii']]
        # lag the travel times predict at a grid node; the misfit looks up C at TT[j] - TT[i]
        tt = np.array([tr.TT for tr in st])                      # (nsta, *grid) seconds

        def pred(k):
            return np.array([tt[j][k] - tt[i][k] for i, j in zip(CC['i1'], CC['j1'])])
        # ESEC node (nearest grid point) for comparison
        glat, glon = xc._grid['LAT'], xc._grid['LON']
        dd = np.hypot(*km_xy(glat, glon, lat0, lon0))
        kes = np.unravel_index(np.argmin(np.where(xc._grid['DEP'] == xc._grid['DEP'][kbest], dd, np.inf)), shape)
        mlag = xc._mlag
        tC = np.arange(-mlag, mlag + 1) / fs
        pairs = []
        # C has one column per combinations_with_replacement(range(n), 2) pair, lag axis tC
        from itertools import combinations_with_replacement
        col = {c: n for n, c in enumerate(combinations_with_replacement(range(len(st)), 2))}
        flips = []
        for k, (i, j) in enumerate(zip(CC['i1'], CC['j1'])):
            c = CC['C'][:, col[(min(i, j), max(i, j))]]
            if i < j:                                            # C(i, j)(tau) = C(j, i)(-tau)
                c = c[::-1]
            flips.append(abs(tC[np.argmax(c)] - lag[k]) <= 1.01 / fs)
            pairs.append(dict(i=int(i), j=int(j), c=round(float(chat[k]), 3), lag=round(float(lag[k]), 2),
                              w=round(float(CC['W2'][k]), 3), pred=round(float(pred(kbest)[k]), 2), pesec=round(float(pred(kes)[k]), 2),
                              curve=b64(q8(c, 0, 1))))
        print(eid, 'curve peak = LAG for', np.mean(flips), 'of pairs', flush=True)
        tref = UTCDateTime(e.start.to_pydatetime())
        names = [tr.stats.station for tr in st]
        tr_out = []
        for tr in f:
            nm = tr.stats.station
            t = tr.times() + (tr.stats.starttime - tref)
            q = en.select(station=nm)
            row = dict(sta=nm, used=nm in names, wf=b64(i8(binned(t, tr.data.astype(float)))))
            if len(q):
                te = q[0].times() + (q[0].stats.starttime - tref)
                row['env'] = b64(q8(binned(te, q[0].data.astype(float), 'mean'), 0, None))
            tr_out.append(row)
        # misfit (min over depth) on the XCOR grid, in km from ESEC
        mm = mis.min(axis=2)
        lat_v, lon_v = glat[:, 0, 0], glon[0, :, 0]
        if not np.all(np.diff(lat_v) != 0):
            lat_v, lon_v = xc.grid_size['lats'], xc.grid_size['lons']
        gx_, _ = km_xy(lat0, lon_v, lat0, lon0)
        _, gy_ = km_xy(lat_v, lon0, lat0, lon0)
        sx, sy = km_xy(np.array([sta.loc[(tr.stats.network, tr.stats.station)].lat for tr in st]),
                       np.array([sta.loc[(tr.stats.network, tr.stats.station)].lon for tr in st]), lat0, lon0)
        bx, by = km_xy(loc.latitude, loc.longitude, lat0, lon0)
        dump(eid, 'env', dict(t0=T0, hz=HZ, band=[E.FREQMIN, E.FREQMAX], lowpass=E.LOWPASS, snr_min=E.SNR_MIN, cmin=xc.Cmin,
                              sta=names, sxy=[[round(float(a), 2), round(float(b_), 2)] for a, b_ in zip(sx, sy)],
                              traces=tr_out, pairs=pairs, mlag_s=round(mlag / fs, 2), fs_env=fs,
                              grid=dict(x=[round(float(v), 3) for v in np.ravel(gx_)], y=[round(float(v), 3) for v in np.ravel(gy_)],
                                        rows=int(mm.shape[0]), cols=int(mm.shape[1]), lo=round(float(mm.min()), 4), hi=round(float(mm.max()), 4),
                                        m=b64(q8(mm))),
                              best=[round(float(bx), 2), round(float(by), 2)], depth=float(xc._grid['DEP'][kbest]),
                              tt=[b64(np.round(100 * t_[:, :, kbest[2]]).astype(np.uint16)) for t_ in tt],
                              npair_used=int((CC['W2'] > 0).sum()), npair=len(pairs)))


# -------------------------------------------------------------------------------------- amp
def amp(args):
    from obspy import read, UTCDateTime
    from scipy.signal import butter, sosfiltfilt
    W = os.path.join(OUT, 'amploc_work', 'data', 'rainier')
    si = pd.read_csv(os.path.join(W, 'staInfo_rainier.txt'), sep=r'\s+', comment='#', header=None, names=['nslc', 'lat', 'lon', 'elev'])
    si['sta'] = si.nslc.str.split('.').str[1]
    si = si.drop_duplicates('sta').set_index('sta')
    F, Q, BETA = 6.0, 200.0, 3.5
    B = np.pi * F / (Q * BETA)
    ev = events()
    ref = pd.read_csv(os.path.join(OUT, 'amploc.csv'))
    con = sqlite3.connect(os.path.join(W, 'amp_rainier.db'))
    for eid in args.events:
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude
        rr = ref[(ref.eventid == eid) & (ref.freq == F)].sort_values('win')
        fax, fx, fy, fla, flo = frame(lat0, lon0)
        deps = np.arange(-4.3, 1.71, 0.5)                    # AmpLoc depth: km below sea level (a.s.l. negative)
        wins = []
        for r in rr.itertuples():
            a = pd.read_sql('select s.scnl, s.amplitude, s.snr from loc_to_amp l join station_amp_loc s on s.amp_key = l.amp_key '
                            'where l.event_key = ?', con, params=(int(r.event_key),))
            a['sta'] = a.scnl.str.split('.').str[0]
            a = a[a.sta.isin(si.index)].drop_duplicates('sta')
            s_ = si.loc[a.sta]
            ax_, ay_ = km_xy(s_.lat.values, s_.lon.values, lat0, lon0)
            el = s_.elev.values / 1000
            lnA = np.log(a.amplitude.values)
            best = np.full(len(fx), np.inf)
            bdep = np.zeros(len(fx))
            for dz in deps:
                rad = np.sqrt((fx[:, None] - ax_[None]) ** 2 + (fy[:, None] - ay_[None]) ** 2 + (dz + el[None]) ** 2)
                xx, yy = np.log(rad), lnA[None] + B * rad
                xm, ym = xx.mean(1, keepdims=True), yy.mean(1, keepdims=True)
                sxy, sxx, syy = ((xx - xm) * (yy - ym)).sum(1), ((xx - xm) ** 2).sum(1), ((yy - ym) ** 2).sum(1)
                slope = sxy / sxx
                r2 = sxy ** 2 / (sxx * syy)
                m = np.where((slope < 0) & (slope > -10), 1 - r2, 1.0)
                k = m < best
                best[k], bdep[k] = m[k], dz
            kb = int(np.argmin(best))
            bx, by, bz = fx[kb], fy[kb], bdep[kb]
            rad = np.sqrt((bx - ax_) ** 2 + (by - ay_) ** 2 + (bz + el) ** 2)
            xx, yy = np.log(rad), lnA + B * rad
            sl, c0 = np.polyfit(xx, yy, 1)
            rx, ry = km_xy(r.latitude, r.longitude, lat0, lon0)
            t0w = (pd.Timestamp(r.start_time) - pd.Timestamp(e.start)).total_seconds()   # window = [t0w, t0w + 15 s)
            wins.append(dict(w=int(r.win), t0=round(float(t0w), 1), start=str(r.start_time), amp=[round(float(v), 3) for v in a.amplitude.values * 1e6],
                             snr=[round(float(v), 1) for v in a.snr.values], sta=list(a.sta),
                             m=b64(q8(best, 0, 1)), best=[round(float(bx), 2), round(float(by), 2), float(bz)],
                             mis=round(float(best[kb]), 3), stored=[round(float(rx), 2), round(float(ry), 2)], stored_mis=float(r.residual),
                             fit=dict(r=[round(float(v), 3) for v in rad], y=[round(float(v), 3) for v in yy], slope=round(float(sl), 3), c=round(float(c0), 3))))
            print(eid, 'win', r.win, 'mine', round(bx, 2), round(by, 2), 'stored', round(float(rx), 2), round(float(ry), 2),
                  'dist', round(float(np.hypot(bx - rx, by - ry)), 2), 'mis', round(float(best[kb]), 3), r.residual, flush=True)
        # 5-7 Hz traces of the stations AmpLoc used (shape only; amplitudes in the DB are response-removed)
        tref = UTCDateTime(e.start.to_pydatetime())
        st = read(os.path.join(OUT, 'waveforms', str(eid), 'event.mseed')).select(channel='??Z')
        names = sorted({s for w in wins for s in w['sta']})
        tr_out = []
        for nm in names:
            q = st.select(station=nm)
            if not len(q):
                continue
            tr = q[0].copy()
            tr.detrend('demean')
            fs = tr.stats.sampling_rate
            y = sosfiltfilt(butter(4, [5, 7], 'bandpass', fs=fs, output='sos'), tr.data.astype(float))
            t = tr.times() + (tr.stats.starttime - tref)
            tr_out.append(dict(sta=nm, wf=b64(i8(binned(t, y)))))
        sx, sy = km_xy(si.loc[names].lat.values, si.loc[names].lon.values, lat0, lon0)
        dump(eid, 'amp', dict(t0=T0, hz=HZ, f=F, Q=Q, beta=BETA, B=round(B, 5), pre=-5, win_s=15,
                              sxy={n: [round(float(a), 2), round(float(b_), 2), round(float(z) / 1000, 3)]
                                   for n, a, b_, z in zip(names, sx, sy, si.loc[names].elev.values)},
                              traces=tr_out, wins=wins, grid=dict(half=HALF, step=STEP, n=len(fax))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pick', 'env', 'amp'])
    ap.add_argument('--events', type=int, nargs='+', default=EVENTS)
    a = ap.parse_args()
    {'pick': pick, 'env': env, 'amp': amp}[a.cmd](a)


if __name__ == '__main__':
    main()
