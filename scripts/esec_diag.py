"""Marine 15 Oct item 3: put picks, envelopes and envelope cross-correlation on one time
reference, and separate where an event *starts* from where it radiates most strongly.

env      (env enveloc) per event, the exact env-loc envelopes (esec_enveloc.envelopes): per
         station the envelope onset (first time above noise + ONSET_FRAC of the rise) and the
         envelope peak, both in s from the ESEC start; and XCOR's observed pair lags
         (lag ~ t_j - t_i), correlation and weight.
         -> data/esec_loc/diag/{env_times,xcor_pairs}.csv
compare  (any env) 1. are XCOR lags onset or peak differentials? compares every XCOR pair lag
         with the same pair's v4-pick, analyst-pick, envelope-onset and envelope-peak
         differences. 2. locates every event from envelope-onset times and from
         envelope-peak times with the pick locator (esec_locate.robust, 3D, 1.5-3.5 km/s,
         stations within 20 km of the first four), and tabulates every location: v4 picks,
         analyst, envelope onset, envelope peak, env-loc, AmpLoc first window, AmpLoc
         strongest window.
         -> data/esec_loc/diag/{lag_compare,locations_all}.csv
figures  (any env) one standard figure per event: same station order (distance to ESEC) and
         the same time axis (s from ESEC start) in every panel.
         -> data/esec_loc/diag/figures/<eventid>.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
DIAG = os.path.join(OUT, 'diag')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
ONSET_FRAC = 0.2       # envelope onset: first sample above noise + 0.2 * (peak - noise)
T_WIN = (-20, 120)     # figure time axis, s from ESEC start


def events():
    return pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start'])


# --------------------------------------------------------------------------------------- env
def env(args):
    import contextlib
    import io
    from enveloc import xcorr_utils
    from enveloc.core import XCOR
    from obspy import UTCDateTime
    import esec_enveloc as E

    os.makedirs(DIAG, exist_ok=True)
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv')).set_index(['net', 'sta'])
    times, pairs = [], []
    for r in events().itertuples():
        f, en = E.envelopes(r, sta)
        if en is None:
            continue
        tref = UTCDateTime(r.start.to_pydatetime())
        for tr in en:
            t = tr.times() + (tr.stats.starttime - tref)
            y = tr.data.astype(float)
            noise = np.percentile(y, 10)
            k = int(np.argmax(y))
            above = np.flatnonzero(y[:k + 1] >= noise + ONSET_FRAC * (y[k] - noise))
            wgt = np.clip(y - noise, 0, None)                      # energy above noise
            times.append(dict(eventid=r.eventid, net=tr.stats.network, sta=tr.stats.station,
                              t_env_onset=round(float(t[above[0]]), 2), t_env_peak=round(float(t[k]), 2),
                              t_env_centroid=round(float(np.sum(t * wgt) / max(np.sum(wgt), 1e-20)), 2),
                              peak_over_noise=round(float(y[k] / max(noise, 1e-20)), 1)))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                xc = XCOR(en, plot=False, interact=False)
                xc.locate()
                s = xc.traces.slice(xc.traces[0].stats.starttime, xc.traces[0].stats.endtime, nearest_sample=True)
                s.detrend('demean')
                CC = xcorr_utils.initial_correlation(xc, s)
        except Exception as ex:  # noqa: BLE001
            print(r.eventid, 'xcor failed', repr(ex)[:80], flush=True)
            continue
        if 'LAG' not in CC:                                  # XCOR found no usable pair
            print(r.eventid, 'no xcor pairs', sorted(CC)[:8], flush=True)
            continue
        st = CC['st']
        lag = CC['LAG'].flatten()[CC['ii']]
        c = CC['maxC'].flatten()[CC['ii']]
        for k, (i, j) in enumerate(zip(CC['i1'], CC['j1'])):
            pairs.append(dict(eventid=r.eventid, sta_i=st[i].stats.station, sta_j=st[j].stats.station,
                              lag=round(float(lag[k]), 2), c=round(float(c[k]), 3), w=round(float(CC['W2'][k]), 3)))
        print(r.eventid, r.name, len(en), 'envelopes', flush=True)
    pd.DataFrame(times).to_csv(os.path.join(DIAG, 'env_times.csv'), index=False)
    pd.DataFrame(pairs).to_csv(os.path.join(DIAG, 'xcor_pairs.csv'), index=False)


# ----------------------------------------------------------------------------------- compare
def _sta_table():
    import esec_locate as L
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv'))
    miss = sta.elev_m.isna()
    sta.loc[miss, 'elev_m'] = L.elevation(sta.lat[miss].values, sta.lon[miss].values)
    return sta


def _locate_times(g, e):
    """Locate one event from one time per station (columns sta, lat, lon, elev_m, t) with the
    pick locator. Returns (lat, lon, n_sta, v, misfit) or None."""
    import esec_locate as L
    g = g.dropna(subset=['t']).drop_duplicates('sta')
    if len(g) < L.MIN_STA:
        return None
    lat0, lon0 = e.latitude, e.longitude
    x, y = L.km_xy(g.lat.values, g.lon.values, lat0, lon0)
    g = g.assign(x=x, y=y, z=g.elev_m.values / 1000)
    first = g.sort_values('t').head(4)
    cx, cy = first.x.median(), first.y.median()
    g = g[np.hypot(g.x - cx, g.y - cy) <= L.MAX_DIST]
    if len(g) < L.MIN_STA:
        return None
    ax = np.arange(-25, 25.01, 0.25)
    gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
    gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))) / 1000
    b, st = L.robust(g[['sta', 'x', 'y', 'z', 't']], (gx, gy, gz), L.VELS)
    if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
        return None
    return (lat0 + b['y'] / 110.57, lon0 + b['x'] / (111.32 * np.cos(np.radians(lat0))), len(st), b['v'], b['misfit'])


def compare(args):
    import esec_locate as L
    ev = events().set_index('eventid')
    et = pd.read_csv(os.path.join(DIAG, 'env_times.csv'))
    xp = pd.read_csv(os.path.join(DIAG, 'xcor_pairs.csv'))
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv'))
    best = pk[pk.best.astype(bool)].drop_duplicates(['eventid', 'method', 'sta'])
    T = {m: best[best.method == m].set_index(['eventid', 'sta']).t_rel for m in ('a4', 'analyst')}
    u = pd.read_csv(os.path.join(OUT, 'picks_used.csv'))
    T['a4_used'] = u[u.method == 'a4'].set_index(['eventid', 'sta']).t
    T['env_onset'] = et.set_index(['eventid', 'sta']).t_env_onset
    T['env_peak'] = et.set_index(['eventid', 'sta']).t_env_peak
    T['env_centroid'] = et.set_index(['eventid', 'sta']).t_env_centroid
    T = {k: v[~v.index.duplicated()] for k, v in T.items()}   # analyst: several orids per event

    # 1. XCOR lag vs each kind of differential time
    rows = []
    for p in xp[xp.w > 0].itertuples():
        row = dict(eventid=p.eventid, sta_i=p.sta_i, sta_j=p.sta_j, lag=p.lag, c=p.c)
        for k, s in T.items():
            a, b = s.get((p.eventid, p.sta_i)), s.get((p.eventid, p.sta_j))
            row[f'd_{k}'] = b - a if a is not None and b is not None else np.nan
        rows.append(row)
    lc = pd.DataFrame(rows)
    lc.to_csv(os.path.join(DIAG, 'lag_compare.csv'), index=False)
    print(f'{len(lc)} weighted XCOR pairs in {lc.eventid.nunique()} events')
    for k in T:
        d = lc.dropna(subset=[f'd_{k}'])
        if len(d) < 5:
            continue
        res = (d.lag - d[f'd_{k}']).abs()
        print(f'  lag vs {k:12s} n {len(d):4d}  median |lag - d| {res.median():5.2f} s  '
              f'within 2 s {np.mean(res <= 2):.0%}  corr {np.corrcoef(d.lag, d[f"d_{k}"])[0, 1]:.2f}')

    # 2. one location table, every method
    sta = _sta_table()
    env_loc = pd.read_csv(os.path.join(OUT, 'enveloc.csv')).set_index('eventid')
    loc = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    loc = loc[loc.variant == '3d_assoc'].set_index(['eventid', 'method'])
    amp = pd.read_csv(os.path.join(OUT, 'amploc.csv'))
    amp6 = amp[amp.freq == 6]
    amp_first = amp6.loc[amp6.groupby('eventid').win.idxmin()].set_index('eventid')
    amp_max = amp6.loc[amp6.groupby('eventid').amplitude.idxmax()].set_index('eventid')
    out = []
    for eid, e in ev.iterrows():
        rec = {}
        for m in ('a4', 'a3', 'analyst'):
            if (eid, m) in loc.index:
                q = loc.loc[(eid, m)]
                rec[m] = (q.lat, q.lon)
        for k in ('env_onset', 'env_peak', 'env_centroid'):
            g = et[et.eventid == eid].merge(sta, on=['net', 'sta']).assign(t=lambda d, k=k: d[f't_{k}'])
            r = _locate_times(g, e)
            if r:
                rec[k] = r[:2]
        if eid in env_loc.index and np.isfinite(env_loc.loc[eid, 'lat']):
            rec['enveloc'] = (env_loc.loc[eid, 'lat'], env_loc.loc[eid, 'lon'])
        if eid in amp_first.index:
            rec['amp_first'] = (amp_first.loc[eid, 'latitude'], amp_first.loc[eid, 'longitude'])
            rec['amp_max'] = (amp_max.loc[eid, 'latitude'], amp_max.loc[eid, 'longitude'])
            rec['amp_max_win'] = int(amp_max.loc[eid, 'win'])
        for m, v in rec.items():
            if m == 'amp_max_win':
                continue
            x, y = L.km_xy(v[0], v[1], e.latitude, e.longitude)
            out.append(dict(eventid=eid, method=m, lat=v[0], lon=v[1], err_km=round(float(np.hypot(x, y)), 2),
                            amp_win=rec['amp_max_win'] if m == 'amp_max' else np.nan))
        print(eid, ' '.join(f"{m}" for m in rec if m != 'amp_max_win'), flush=True)
    la = pd.DataFrame(out)
    la.to_csv(os.path.join(DIAG, 'locations_all.csv'), index=False)
    w = la.pivot_table(index='eventid', columns='method', values='err_km')
    print('\nmedian km from ESEC (events located by each):')
    print(w.median().round(2).to_string())
    for a, b in [('a4', 'env_onset'), ('a4', 'env_peak'), ('env_onset', 'env_peak'), ('enveloc', 'env_peak'),
                 ('enveloc', 'env_onset'), ('enveloc', 'a4'), ('enveloc', 'env_centroid'), ('a4', 'env_centroid'), ('amp_max', 'env_peak'), ('amp_first', 'amp_max')]:
        d = []
        for eid, g in la.groupby('eventid'):
            g = g.set_index('method')
            if a in g.index and b in g.index:
                e = ev.loc[eid]
                x1, y1 = L.km_xy(g.loc[a, 'lat'], g.loc[a, 'lon'], e.latitude, e.longitude)
                x2, y2 = L.km_xy(g.loc[b, 'lat'], g.loc[b, 'lon'], e.latitude, e.longitude)
                d.append(np.hypot(x1 - x2, y1 - y2))
        if d:
            print(f'  {a:9s} <-> {b:9s} n {len(d):3d}  median separation {np.median(d):5.2f} km')


# ----------------------------------------------------------------------------------- figures
def figures(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from obspy import read, UTCDateTime
    from scipy.signal import butter, hilbert, sosfiltfilt
    import esec_locate as L

    fd = os.path.join(DIAG, 'figures')
    os.makedirs(fd, exist_ok=True)
    ev = events().set_index('eventid')
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv')).set_index(['net', 'sta'])
    et = pd.read_csv(os.path.join(DIAG, 'env_times.csv'))
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv'))
    used = pd.read_csv(os.path.join(OUT, 'picks_used.csv'))
    la = pd.read_csv(os.path.join(DIAG, 'locations_all.csv'))
    amp = pd.read_csv(os.path.join(OUT, 'amploc.csv'))
    amp6 = amp[amp.freq == 6]
    MCOL = {'a4': 'tab:red', 'analyst': 'k', 'env_onset': 'tab:green', 'env_peak': 'tab:purple', 'env_centroid': 'tab:pink',
            'enveloc': 'tab:orange', 'amp_first': 'tab:cyan', 'amp_max': 'tab:blue'}
    MLAB = {'a4': 'v4 picks (onset)', 'analyst': 'analyst picks', 'env_onset': 'envelope onsets',
            'env_peak': 'envelope peaks', 'env_centroid': 'envelope centroids', 'enveloc': 'env-loc (XCOR)', 'amp_first': 'AmpLoc first window',
            'amp_max': 'AmpLoc strongest window'}
    ids = args.events or sorted(la.eventid.unique())
    for eid in ids:
        if eid not in ev.index or not os.path.exists(os.path.join(OUT, 'waveforms', str(eid), 'event.mseed')):
            continue
        e = ev.loc[eid]
        tref = UTCDateTime(e.start.to_pydatetime())
        st = read(os.path.join(OUT, 'waveforms', str(eid), 'event.mseed')).select(channel='??Z')
        ids_ = sorted({(tr.stats.network, tr.stats.station) for tr in st} & set(sta.index))
        dist = {k: float(np.hypot(*L.km_xy(sta.loc[k].lat, sta.loc[k].lon, e.latitude, e.longitude))) for k in ids_}
        order = [k for k in sorted(dist, key=dist.get) if dist[k] <= 40]
        if not order:
            continue
        E_ = et[et.eventid == eid].drop_duplicates('sta').set_index('sta')
        fig = plt.figure(figsize=(18, max(7, 0.32 * len(order) + 2.5)))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.0], wspace=0.08)
        aw, ae, am = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        ae.sharey(aw)
        for k, ns in enumerate(order):
            tr = st.select(network=ns[0], station=ns[1])
            band = next((b for b in L.PREF if tr.select(channel=b + 'Z')), None)
            if band is None:
                continue
            tr = tr.select(channel=band + 'Z').copy().merge(method=1, fill_value=0)[0]
            tr.detrend('demean')
            tr.trim(tref + T_WIN[0], tref + T_WIN[1])
            if tr.stats.npts < 10:
                continue
            fs = tr.stats.sampling_rate
            tt = tr.times() + (tr.stats.starttime - tref)
            yw = sosfiltfilt(butter(4, [1, min(20, 0.45 * fs)], 'bandpass', fs=fs, output='sos'), tr.data.astype(float))
            aw.plot(tt, k + 0.45 * yw / (np.abs(yw).max() + 1e-12), 'k', lw=0.35)
            # same band and smoothing as env-loc, for display (env-loc itself drops low-SNR traces)
            ye = sosfiltfilt(butter(3, [1, 8], 'bandpass', fs=fs, output='sos'), tr.data.astype(float))
            env_ = np.abs(hilbert(ye))
            env_ = sosfiltfilt(butter(2, 0.2, 'lowpass', fs=fs, output='sos'), env_)
            on = ns[1] in E_.index
            ae.fill_between(tt, k - 0.45, k - 0.45 + 0.9 * env_ / (env_.max() + 1e-12), color='tab:purple' if on else '0.75',
                            alpha=0.35 if on else 0.4, lw=0)
            if on:
                ae.plot(E_.loc[ns[1], 't_env_onset'], k - 0.45, '^', color='tab:green', ms=6)
                ae.plot(E_.loc[ns[1], 't_env_peak'], k + 0.45, 'v', color='tab:purple', ms=6)
            for m, c in (('a4', 'tab:red'), ('a3', 'tab:blue'), ('analyst', 'k')):
                q = pk[(pk.eventid == eid) & (pk.method == m) & (pk.sta == ns[1])]
                u = used[(used.eventid == eid) & (used.method == m) & (used.sta == ns[1])]
                for r in q.itertuples():
                    if T_WIN[0] <= r.t_rel <= T_WIN[1]:
                        lw, ls = (2, '-') if r.t_rel in u.t.values else (0.8, ':')
                        for ax_ in (aw, ae):
                            ax_.plot([r.t_rel] * 2, [k - .45, k + .45], color=c, lw=lw, ls=ls)
        a = amp6[amp6.eventid == eid].sort_values('win')
        if len(a):
            for r in a.itertuples():
                t0 = (pd.Timestamp(r.start_time) - pd.Timestamp(e.start)).total_seconds()   # window [t0, t0 + 15 s)
                best = r.amplitude == a.amplitude.max()
                ae.axvspan(t0, t0 + 15, ymin=0.985, ymax=1, color='tab:blue', alpha=0.9 if best else 0.25, lw=0)
            ae.text(T_WIN[0] + 1, len(order) - 0.1, 'AmpLoc 15 s windows (dark = strongest, used)', fontsize=7, color='tab:blue', va='bottom')
        for ax_ in (aw, ae):
            ax_.set_xlim(*T_WIN)
            ax_.set_ylim(-1, len(order))
            ax_.axvline(0, color='0.6', lw=0.6, ls='--')
        aw.set_yticks(range(len(order)))
        aw.set_yticklabels([f'{ns[1]} {dist[ns]:.1f} km' for ns in order], fontsize=7)
        for lab, ns in zip(aw.get_yticklabels(), order):
            lab.set_color('k' if ((pk.eventid == eid) & (pk.sta == ns[1])).any() else '0.55')
        ae.tick_params(axis='y', left=False, labelleft=False)
        aw.set_title('Z 1–20 Hz; picks: red v4, blue v3, black analyst (thick = used)', fontsize=8)
        ae.set_title('env-loc band envelope (1–8 Hz, 0.2 Hz smoothing); ▲ onset ▼ peak; grey = dropped by env-loc SNR', fontsize=8)
        aw.set_xlabel('s from ESEC start (same axis in both panels)', fontsize=8)
        ae.set_xlabel('s from ESEC start', fontsize=8)
        # map
        h = 15
        cosl = np.cos(np.radians(e.latitude))
        for ns in order:
            s = sta.loc[ns]
            am.plot(s.lon, s.lat, '^', ms=5, mfc='w', mec='0.4')
            am.text(s.lon, s.lat, ' ' + ns[1], fontsize=6, color='0.4', clip_on=True)
        am.plot(e.longitude, e.latitude, '*', ms=16, color='gold', mec='k', label='ESEC', zorder=5)
        for end, mk in (('top', 'P'), ('toe', 'X')):
            if pd.notna(e[f'{end}Lat']):
                am.plot(e[f'{end}Lon'], e[f'{end}Lat'], mk, color='gold', mec='k', ms=9, label=f'ESEC {end}', zorder=5)
        if len(a):
            am.plot(a.longitude, a.latitude, '-', color='tab:blue', lw=1, alpha=0.6)
            for r in a.itertuples():
                am.text(r.longitude, r.latitude, f' {r.win + 1}', fontsize=6, color='tab:blue')
        for r in la[la.eventid == eid].itertuples():
            am.plot(r.lon, r.lat, 'o', ms=9, mfc=MCOL[r.method], mec='w', zorder=6,
                    label=f'{MLAB[r.method]}: {r.err_km:.1f} km')
        am.set_xlim(e.longitude - h / (111.32 * cosl), e.longitude + h / (111.32 * cosl))
        am.set_ylim(e.latitude - h / 110.57, e.latitude + h / 110.57)
        am.set_aspect(1 / cosl)
        am.legend(fontsize=6.5, loc='lower left')
        am.set_title('30 km frame; AmpLoc track numbered by window', fontsize=8)
        am.yaxis.tick_right()
        am.tick_params(labelsize=7)
        fig.suptitle(f"ESEC {eid}: {e['name']}  {e.start}  {e['type']}  (quality {e.otherdataquality1to5})", fontsize=10)
        fig.savefig(os.path.join(fd, f'{eid}.png'), dpi=85, bbox_inches='tight')
        plt.close(fig)
        print('fig', eid, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['env', 'compare', 'figures'])
    ap.add_argument('--events', type=int, nargs='*')
    a = ap.parse_args()
    dict(env=env, compare=compare, figures=figures)[a.cmd](a)


if __name__ == '__main__':
    main()
