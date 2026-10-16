"""Record sections for the worst non-flood pick locations (dashboard section 26 table, error > 5 km).

One figure per (event, model): vertical traces (1-20 Hz) ordered by distance from the ESEC point,
stations used in the location in black, other stations within reach in grey. On each trace:
the model's pick (red = mistimed, |residual at ESEC| > 1.5 s; dotted = picked but not used),
the predicted P if the source were at the ESEC point (best v and origin time fitted there, blue),
and the predicted P from the model's own location (3d_assoc v and t0, green).

Run in the `surface` env:
    ~/miniconda3/envs/surface/bin/python scripts/esec_maxerr_waveforms.py
Out: data/esec_loc/class_maxerr/waveforms/esec<id>_<model>.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from obspy import UTCDateTime, read  # noqa: E402
from scipy.signal import butter, hilbert, sosfiltfilt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402
from esec_class_maxerr import ORDER, stations  # noqa: E402

OUT = L.OUT
CM = os.path.join(OUT, 'class_maxerr')
DST = os.path.join(CM, 'waveforms')
FAR = 5.0
FL = ORDER[-1]
EXTRA_KM = 5.0      # also show unused stations up to this far beyond the farthest used one
MLAB = {'a4': 'v4', 'a3': 'v3'}


def dist3d(sta, lat0, lon0, z0):
    x, y = L.km_xy(sta.lat.values, sta.lon.values, lat0, lon0)
    return np.sqrt(x ** 2 + y ** 2 + (sta.elev_m.values / 1000 - z0) ** 2)


def main():
    os.makedirs(DST, exist_ok=True)
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'), parse_dates=['start']).set_index('eventid')
    E = pd.read_csv(os.path.join(CM, 'events.csv'))
    S = pd.read_csv(os.path.join(CM, 'stations.csv'))
    pk = pd.read_csv(os.path.join(OUT, 'picks.csv'))
    loc = pd.read_csv(os.path.join(OUT, 'locations.csv'))
    loc = loc[loc.variant == '3d_assoc'].set_index(['eventid', 'method'])
    sta = stations().drop_duplicates(['net', 'sta'])
    W = E[(E.cls != FL) & (E.err_km > FAR)].sort_values('err_km', ascending=False)
    for r in W.itertuples():
        eid, m = int(r.eventid), r.method
        e, lc = ev.loc[eid], loc.loc[(eid, m)]
        tref = UTCDateTime(e.start.to_pydatetime())
        st = read(os.path.join(OUT, 'waveforms', str(eid), 'event.mseed')).select(channel='??Z')
        have = {(tr.stats.network, tr.stats.station) for tr in st}
        s = sta[sta.set_index(['net', 'sta']).index.isin(have)].copy()
        z0 = float(L.elevation(np.array([e.latitude]), np.array([e.longitude]))[0]) / 1000
        s['d_esec'] = dist3d(s, e.latitude, e.longitude, z0)
        s['d_loc'] = dist3d(s, lc.lat, lc.lon, lc.elev_km)
        u = S[(S.eventid == eid) & (S.method == m)].set_index('sta')
        # ESEC-point fit (v, t0) from the used picks, as in esec_class_maxerr.py
        t0e = float(np.median(u.t - u.res_esec - u.dist_esec_km / r.v_esec))
        dmax = s[s.sta.isin(u.index)].d_esec.max() + EXTRA_KM
        s = s[s.sta.isin(u.index) | (s.d_esec <= dmax)].sort_values('d_esec')
        p_m = pk[(pk.eventid == eid) & (pk.method == m)]
        tt_all = list(u.t) + list(t0e + s.d_esec / r.v_esec) + list(lc.t0_rel + s.d_loc / lc.v_kms)
        tw = (min(tt_all) - 12, max(max(tt_all) + 18, min(tt_all) + 40))

        n = len(s)
        fig, ax = plt.subplots(figsize=(11, 0.42 * n + 2.2))
        for k, q in enumerate(s.itertuples()):
            tr = st.select(network=q.net, station=q.sta)
            band = next((b for b in L.PREF if tr.select(channel=b + 'Z')), None)
            used = q.sta in u.index
            col = 'k' if used else '0.6'
            if band is not None:
                tr = tr.select(channel=band + 'Z').copy().merge(method=1, fill_value=0)[0]
                tr.detrend('demean')
                tr.trim(tref + tw[0] - 5, tref + tw[1] + 5)
            if band is not None and tr.stats.npts > 10:
                fs = tr.stats.sampling_rate
                t = tr.times() + (tr.stats.starttime - tref)
                y = sosfiltfilt(butter(4, [1, min(20, 0.45 * fs)], 'bandpass', fs=fs, output='sos'), tr.data.astype(float))
                i = (t >= tw[0]) & (t <= tw[1])
                y = y / (np.abs(y[i]).max() + 1e-12)
                env = sosfiltfilt(butter(2, 0.5, 'lowpass', fs=fs, output='sos'), np.abs(hilbert(y)))
                ax.fill_between(t, k, k + 0.45 * env, color='tab:purple', alpha=0.15, lw=0)
                ax.plot(t, k + 0.42 * y, color=col, lw=0.4)
            # predicted arrivals
            te, tl = t0e + q.d_esec / r.v_esec, lc.t0_rel + q.d_loc / lc.v_kms
            ax.plot([te] * 2, [k - .48, k + .48], color='tab:blue', lw=1.6, ls='--')
            ax.plot([tl] * 2, [k - .48, k + .48], color='tab:green', lw=1.6, ls=':')
            # the model's picks: used one solid (red if mistimed), others dotted
            for p in p_m[p_m.sta == q.sta].itertuples():
                if not tw[0] <= p.t_rel <= tw[1]:
                    continue
                if used and abs(p.t_rel - u.loc[q.sta, 't']) < 1e-6:
                    bad = bool(u.loc[q.sta, 'bad'])
                    ax.plot([p.t_rel] * 2, [k - .48, k + .48], color='tab:red' if bad else 'tab:orange', lw=2.4)
                else:
                    ax.plot([p.t_rel] * 2, [k - .48, k + .48], color='tab:orange', lw=1, ls=(0, (1, 1)))
            lab = f'{q.sta}  {q.d_esec:.1f} km'
            if used:
                lab += f'   {u.loc[q.sta, "res_esec"]:+.1f} s'
            ax.text(tw[1] + 0.01 * (tw[1] - tw[0]), k, lab, fontsize=8, va='center', color='tab:red' if used and u.loc[q.sta, 'bad'] else col,
                    fontweight='bold' if used else 'normal')
        ax.axvline(0, color='0.7', lw=0.6)
        ax.set_xlim(*tw)
        ax.set_ylim(-0.8, n - 0.2)
        ax.set_yticks([])
        for sp in ('left', 'right', 'top'):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel('s from ESEC start (grey line = ESEC start)')
        ax.set_title(f'ESEC {eid} · {e["name"]} · {e["type"]} · {MLAB[m]} located {r.err_km:.1f} km from ESEC '
                     f'(v {lc.v_kms:.1f} km/s; at ESEC point best v {r.v_esec:.1f})', fontsize=10, loc='left')
        h = [plt.Line2D([], [], color='tab:orange', lw=2.4, label=f'{MLAB[m]} pick used'),
             plt.Line2D([], [], color='tab:red', lw=2.4, label='used, mistimed (> 1.5 s at ESEC)'),
             plt.Line2D([], [], color='tab:orange', lw=1, ls=(0, (1, 1)), label='pick not used'),
             plt.Line2D([], [], color='tab:blue', lw=1.6, ls='--', label='predicted P, source at ESEC'),
             plt.Line2D([], [], color='tab:green', lw=1.6, ls=':', label=f'predicted P, {MLAB[m]} location')]
        fig.legend(handles=h, loc='lower center', ncol=5, fontsize=8, frameon=False)
        fig.text(0.99, 0.995, 'label: station, 3D km to ESEC, residual at ESEC (used picks)', ha='right', va='top', fontsize=7, color='0.4')
        fig.tight_layout(rect=(0, 0.9 / (0.42 * n + 2.2), 1, 1))
        fn = os.path.join(DST, f'esec{eid}_{m}.png')
        fig.savefig(fn, dpi=90)
        plt.close(fig)
        print(fn, n, 'traces', f'{tw[0]:.0f}..{tw[1]:.0f} s')


if __name__ == '__main__':
    main()
