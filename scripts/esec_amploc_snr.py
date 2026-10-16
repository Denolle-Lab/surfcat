"""Marine 15 Oct item 4: SNR-weighted AmpLoc. Does weighting stations by signal-to-noise in the
amplitude fit stop the late-window drift?

Re-runs AmpLoc's grid fit on AmpLoc's own grid (30 x 30 km around the
summit) on the corrected station amplitudes and SNRs AmpLoc stored for every
15 s window (isolated DB, amp_method_id 140): ln A + B r = c + s ln r, B = pi f / (Q beta),
Q 200, beta 3.5 km/s; misfit 1 - R^2 over a DEM-free grid x depth, slope must be in (-10, 0).
The fit becomes a weighted least squares with per-station weights:

  none     every station 1 (= AmpLoc as run)
  lnsnr    w = max(ln SNR, 0): SNR 1 -> 0, SNR e -> 1, SNR 20 -> 3
  snr      w = min(SNR, 20) - 1, floored at 0
  gate2    w = 1 if SNR >= 2 else 0
  gate3    w = 1 if SNR >= 3 else 0
  lnsnr_valid  lnsnr weights, but the window is dropped unless >= MIN_STA stations have SNR >= 2
A window is located only if at least MIN_STA stations have weight > 0.

    python scripts/esec_amploc_snr.py                                   # AmpLoc as run (15 s windows)
    python scripts/esec_amploc_snr.py --csv data/esec_loc/amploc_win/amploc_w5.csv --tag w5
Out: data/esec_loc/amploc_snr[_<tag>]/{windows.csv, summary.csv}
"""
import argparse
import os
import sqlite3

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
W = os.path.join(OUT, 'amploc_work', 'data', 'rainier')
DST = os.path.join(OUT, 'amploc_snr')
F, Q, BETA = 6.0, 200.0, 3.5
B = np.pi * F / (Q * BETA)
# AmpLoc's own grid (rainier_config_full.yaml): 30 x 30 km centred on the summit, 0.5 km, refined
# to 0.25 km around the best node; depth -4.3 km (a.s.l. negative) down 4 km in 1 km steps
RAINIER = (46.85194, -121.76009)
HALF, STEP = 15.0, 0.25
DEPS = np.arange(-4.3, -0.29, 0.5)
MIN_STA = 5
SCHEMES = {
    'none': lambda s: np.ones_like(s),
    'lnsnr': lambda s: np.clip(np.log(s), 0, None),
    'snr': lambda s: np.clip(np.minimum(s, 20) - 1, 0, None),
    'gate2': lambda s: (s >= 2).astype(float),
    'gate3': lambda s: (s >= 3).astype(float),
    'lnsnr_valid': lambda s: np.clip(np.log(s), 0, None) * ((s >= 2).sum() >= MIN_STA),
}


def km_xy(lat, lon, lat0, lon0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


def fit(ax_, ay_, el, lnA, w, gx, gy):
    """Best grid node (index, depth, misfit) of the weighted AmpLoc fit."""
    w = w / w.sum()
    best, bdep = np.full(len(gx), np.inf), np.zeros(len(gx))
    for dz in DEPS:
        rad = np.sqrt((gx[:, None] - ax_[None]) ** 2 + (gy[:, None] - ay_[None]) ** 2 + (dz + el[None]) ** 2)
        xx, yy = np.log(rad), lnA[None] + B * rad
        xm, ym = (xx * w).sum(1, keepdims=True), (yy * w).sum(1, keepdims=True)
        sxy = (w * (xx - xm) * (yy - ym)).sum(1)
        sxx, syy = (w * (xx - xm) ** 2).sum(1), (w * (yy - ym) ** 2).sum(1)
        slope = sxy / sxx
        m = np.where((slope < 0) & (slope > -10), 1 - sxy ** 2 / (sxx * syy), 1.0)
        k = m < best
        best[k], bdep[k] = m[k], dz
    kb = int(np.argmin(best))
    return kb, bdep[kb], best[kb]


def main():
    global DST
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(OUT, 'amploc.csv'))
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    if args.tag:
        DST = DST + '_' + args.tag
    os.makedirs(DST, exist_ok=True)
    si = pd.read_csv(os.path.join(W, 'staInfo_rainier.txt'), sep=r'\s+', comment='#', header=None, names=['nslc', 'lat', 'lon', 'elev'])
    si['sta'] = si.nslc.str.split('.').str[1]
    si = si.drop_duplicates('sta').set_index('sta')
    ev = pd.read_csv(os.path.join(OUT, 'events.csv')).set_index('eventid')
    ref = pd.read_csv(args.csv)
    ref = ref[ref.freq == F]
    con = sqlite3.connect(os.path.join(W, 'amp_rainier.db'))
    g1 = np.arange(-HALF, HALF + 1e-9, STEP)
    rows = []
    for eid, rr in ref.groupby('eventid'):
        e = ev.loc[eid]
        lat0, lon0 = e.latitude, e.longitude
        cx, cy = km_xy(RAINIER[0], RAINIER[1], lat0, lon0)       # grid centre in the ESEC frame
        gx, gy = [a.ravel() for a in np.meshgrid(cx + g1, cy + g1)]
        for r in rr.sort_values('win').itertuples():
            a = pd.read_sql('select s.scnl, s.amplitude, s.snr from loc_to_amp l join station_amp_loc s on s.amp_key = l.amp_key '
                            'where l.event_key = ?', con, params=(int(r.event_key),))
            a['sta'] = a.scnl.str.split('.').str[0]
            a = a[a.sta.isin(si.index)].drop_duplicates('sta')
            s_ = si.loc[a.sta]
            ax_, ay_ = km_xy(s_.lat.values, s_.lon.values, lat0, lon0)
            el, lnA, snr = s_.elev.values / 1000, np.log(a.amplitude.values), a.snr.values.astype(float)
            sx, sy = km_xy(r.latitude, r.longitude, lat0, lon0)
            for name, f in SCHEMES.items():
                w = f(snr)
                # SARA sample at start_time = median envelope over [start_time, start_time + window)
                t_start = (pd.Timestamp(r.start_time) - pd.Timestamp(e.start)).total_seconds()
                row = dict(eventid=eid, win=int(r.win), t_start=t_start, win_s=int(r.duration), scheme=name,
                           n_sta=len(a), n_weighted=int((w > 0).sum()), med_snr=round(float(np.median(snr)), 2),
                           amp=float(r.amplitude), stored_x=round(float(sx), 2), stored_y=round(float(sy), 2))
                if (w > 0).sum() >= MIN_STA:
                    kb, dz, mis = fit(ax_[w > 0], ay_[w > 0], el[w > 0], lnA[w > 0], w[w > 0], gx, gy)
                    row.update(x=round(float(gx[kb]), 2), y=round(float(gy[kb]), 2), depth=dz, misfit=round(float(mis), 3),
                               err_km=round(float(np.hypot(gx[kb], gy[kb])), 2))
                rows.append(row)
        print(eid, e['name'], len(rr), 'windows', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(DST, 'windows.csv'), index=False)

    # check: the unweighted refit reproduces AmpLoc's stored windows
    n0 = d[d.scheme == 'none']
    dd = np.hypot(n0.x - n0.stored_x, n0.y - n0.stored_y)
    print(f'\nreproduction (none vs stored): median {dd.median():.2f} km, max {dd.max():.2f} km, {np.mean(dd <= 0.5):.0%} within 0.5 km')

    # per event and scheme: location of the strongest window (AmpLoc's choice), drift of later windows
    S = []
    for (eid, sc), g in d.groupby(['eventid', 'scheme']):
        g = g.sort_values('win')
        kmax = g.amp.idxmax()
        rmax = g.loc[kmax]
        later = g[(g.win > rmax.win) & g.x.notna()]
        loc_ok = g[g.x.notna()]
        S.append(dict(eventid=eid, scheme=sc, max_win=int(rmax.win), err_max_km=rmax.get('err_km', np.nan),
                      n_win_located=len(loc_ok),
                      late_drift_km=round(float(np.hypot(later.x - rmax.x, later.y - rmax.y).max()), 2) if len(later) and pd.notna(rmax.x) else np.nan,
                      track_len_km=round(float(np.hypot(np.diff(loc_ok.x), np.diff(loc_ok.y)).sum()), 2) if len(loc_ok) > 1 else 0.0,
                      last_err_km=loc_ok.err_km.iloc[-1] if len(loc_ok) else np.nan))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(DST, 'summary.csv'), index=False)
    pd.set_option('display.width', 200)
    print('\nper scheme (medians over events; late drift = farthest later window from the strongest one):')
    print(S.groupby('scheme')[['err_max_km', 'late_drift_km', 'track_len_km', 'last_err_km', 'n_win_located']].median().round(2)
          .reindex(list(SCHEMES)).to_string())
    print('\npaired with none (events where both locate the strongest window):')
    base = S[S.scheme == 'none'].set_index('eventid')
    for sc in list(SCHEMES)[1:]:
        o = S[S.scheme == sc].set_index('eventid')
        k = o.index[o.err_max_km.notna() & base.reindex(o.index).err_max_km.notna()]
        kd = k[o.loc[k].late_drift_km.notna() & base.loc[k].late_drift_km.notna()]
        print(f'  {sc:12s} n {len(k):2d}  strongest-window err {base.loc[k].err_max_km.median():.2f} -> {o.loc[k].err_max_km.median():.2f} km'
              f'  | late drift n {len(kd):2d}: {base.loc[kd].late_drift_km.median():.2f} -> {o.loc[kd].late_drift_km.median():.2f} km')
    pw = d.pivot_table(index=['eventid', 'win'], columns='scheme', values='err_km')
    print('\nper window, paired with none (windows both locate), by window median SNR:')
    snr_w = d[d.scheme == 'none'].set_index(['eventid', 'win']).med_snr
    for sc in ['lnsnr', 'lnsnr_valid']:
        q = pw[['none', sc]].dropna().join(snr_w)
        for lo, hi in [(0, 1.5), (1.5, 3), (3, 1e9)]:
            z = q[(q.med_snr > lo) & (q.med_snr <= hi)]
            if len(z):
                print(f'  {sc:12s} SNR {lo:g}-{hi:g}: n {len(z):3d}  err {z.none.median():.2f} -> {z[sc].median():.2f} km')
    print('\nESEC 176 Carbon Glacier, window by window:')
    c = d[d.eventid == 176].pivot_table(index='win', columns='scheme', values='err_km').reindex(columns=list(SCHEMES))
    c['med_snr'] = d[(d.eventid == 176) & (d.scheme == 'none')].set_index('win').med_snr
    print(c.round(1).to_string())


if __name__ == '__main__':
    main()
