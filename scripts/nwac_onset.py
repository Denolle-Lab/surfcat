"""Find the avalanche signal in each NWAC search window without using the NWAC location.

Per station (vertical, HH > BH > EH): 1-8 Hz (the env-loc band), envelope, 10 s RMS, 1 sample/s,
divided by the station's median over the whole fetched window -> SNR(t). Network statistic =
median log10 SNR over the stations within NET_KM of the volcano summit. The event is the largest
network peak inside the search window (reported time +-30/60 min); its start is the last time
before the peak where the statistic is below log10(ON_SNR). Accepted as the avalanche when the
peak is >= OK_SNR and the statistic stays above ON_SNR for >= OK_DUR s (an avalanche is emergent
and long; a 10 s spike is an earthquake or an explosion). The largest other peak more than SEP s
outside the event (where the statistic is above 1.5) is recorded to flag two comparable signals.

Writes ESEC-style tables so the ESEC location scripts run unchanged (scripts/nwac_loc.py):
start = detected onset, latitude/longitude = NWAC point (reference only; sets the km frame);
events.csv holds the accepted detections only.

    ~/miniconda3/envs/surface/bin/python scripts/nwac_onset.py
Out: data/nwac_loc/{detections.csv, events.csv, waveforms/<eventid>/event.mseed,
     onset/<eventid>.png}
"""
import os
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from scipy.signal import hilbert

warnings.filterwarnings('ignore')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'nwac_loc')
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959)}
PREF = ['HH', 'BH', 'EH']
NET_KM, MIN_NET = 15.0, 4
RMS_S, ON_SNR, SEP = 10, 2.0, 120
OK_SNR, OK_DUR = 2.5, 20
PRE, POST = 180, 420


def km(lat, lon, lat0, lon0):
    return np.hypot((np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57)


def snr_traces(st, t0, n):
    """{sta: SNR(t) at 1 sample/s from t0, n samples}, gaps NaN."""
    out = {}
    for ns in sorted({(tr.stats.network, tr.stats.station) for tr in st}):
        s = st.select(network=ns[0], station=ns[1])
        band = next((b for b in PREF if s.select(channel=b + 'Z')), None)
        if band is None:
            continue
        s = s.select(channel=band + 'Z').copy()
        s.detrend('demean')
        s.taper(max_percentage=None, max_length=5)
        s.filter('bandpass', freqmin=1.0, freqmax=8.0, corners=3, zerophase=True)
        x = np.full(n, np.nan)
        for tr in s:
            sr = tr.stats.sampling_rate
            e = np.abs(hilbert(tr.data.astype(float))) ** 2
            k = int(RMS_S * sr)
            rms = np.sqrt(np.convolve(e, np.ones(k) / k, mode='same'))
            i0 = int(round(tr.stats.starttime - t0))
            step = int(sr)
            v = rms[::step]
            lo, hi = max(i0, 0), min(i0 + len(v), n)
            if hi > lo:
                x[lo:hi] = v[lo - i0:hi - i0]
        med = np.nanmedian(x)
        if np.isfinite(med) and med > 0:
            out[ns] = x / med
    return out


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ev = pd.read_csv(os.path.join(OUT, 'candidates.csv'), parse_dates=['t_ref', 'search_start', 'search_end'])
    sta = pd.read_csv(os.path.join(OUT, 'stations.csv')).set_index(['net', 'sta'])
    os.makedirs(os.path.join(OUT, 'onset'), exist_ok=True)
    rows = []
    for r in ev.itertuples():
        st = read(os.path.join(OUT, 'waveforms', r.eventid, 'search.mseed'))
        t0 = min(tr.stats.starttime for tr in st)
        n = int(max(tr.stats.endtime for tr in st) - t0) + 1
        S = snr_traces(st, t0, n)
        lat0, lon0 = SUMMITS[r.volcano]
        d = {ns: float(km(sta.loc[ns].lat, sta.loc[ns].lon, lat0, lon0)) for ns in S if ns in sta.index}
        net = [ns for ns in S if d.get(ns, 1e9) <= NET_KM]
        if len(net) < MIN_NET:
            net = sorted(d, key=d.get)[:MIN_NET]
        stat = np.nanmedian(np.log10(np.stack([S[ns] for ns in net])), axis=0)
        tt = np.array([t0 + i for i in range(n)])
        rel = np.array([t - UTCDateTime(r.t_ref.to_pydatetime()) for t in tt])
        win = (tt >= UTCDateTime(r.search_start.to_pydatetime())) & (tt <= UTCDateTime(r.search_end.to_pydatetime()))
        s = np.where(win, stat, -np.inf)
        ip = int(np.nanargmax(s))
        i = ip
        while i > 0 and stat[i - 1] >= np.log10(ON_SNR):
            i -= 1
        j = ip
        while j < n - 1 and stat[j + 1] >= np.log10(ON_SNR):
            j += 1
        a, b = ip, ip
        while a > 0 and stat[a - 1] >= np.log10(1.5):
            a -= 1
        while b < n - 1 and stat[b + 1] >= np.log10(1.5):
            b += 1
        s2 = s.copy()
        s2[max(0, a - SEP):b + SEP] = -np.inf
        ip2 = int(np.nanargmax(s2))
        start = tt[i]
        rows.append(dict(eventid=r.eventid, start=start.datetime, det_peak=tt[ip].datetime, det_offset_s=round(rel[i]),
                         det_peak_snr=round(10 ** stat[ip], 1), det_dur_s=j - i, det_n_net=len(net),
                         det_ok=bool(10 ** stat[ip] >= OK_SNR and j - i >= OK_DUR),
                         det_second_snr=round(10 ** s2[ip2], 1) if np.isfinite(s2[ip2]) else np.nan,
                         det_second_offset_s=round(rel[ip2]) if np.isfinite(s2[ip2]) else np.nan))
        st.trim(start - PRE, start + POST).write(os.path.join(OUT, 'waveforms', r.eventid, 'event.mseed'), format='MSEED')

        order = sorted(S, key=lambda ns: d.get(ns, 1e9))
        fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.4]))
        ax[0].plot(rel / 60, 10 ** stat, 'k', lw=0.8)
        ax[0].axhline(ON_SNR, color='0.6', ls=':')
        ax[0].axvspan(rel[win][0] / 60, rel[win][-1] / 60, color='C0', alpha=0.06)
        ax[0].axvline(0, color='C0', lw=1, label='NWAC time')
        ax[0].axvline(rel[i] / 60, color='C3', lw=1, label=f'detected start ({rel[i]:+.0f} s)')
        ax[0].set_yscale('log')
        ax[0].set_ylabel(f'network median SNR\n({len(net)} sta <= {NET_KM:.0f} km of summit)')
        ax[0].legend(loc='upper right', fontsize=8)
        ax[0].set_title(f'{r.eventid}  {r.name}  D{r.d_size} {r.trigger}  peak SNR {10 ** stat[ip]:.1f}, '
                        f'{j - i} s above {ON_SNR:g}; {"accepted" if rows[-1]["det_ok"] else "REJECTED"}; '
                        f'second peak SNR {rows[-1]["det_second_snr"]}')
        for k, ns in enumerate(order):
            y = np.log10(np.clip(S[ns], 1e-3, None))
            ax[1].plot(rel / 60, k + 0.25 * y, lw=0.5, color='C3' if ns in net else 'k')
        ax[1].set_yticks(range(len(order)))
        ax[1].set_yticklabels([f'{ns[1]} {d.get(ns, np.nan):.0f} km' for ns in order], fontsize=7)
        ax[1].axvline(0, color='C0', lw=1)
        ax[1].axvline(rel[i] / 60, color='C3', lw=1)
        ax[1].set_xlabel('minutes from NWAC time')
        ax[1].set_ylabel('log10 SNR (10 s RMS, 1-8 Hz), by distance to summit')
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'onset', f'{r.eventid}.png'), dpi=110)
        plt.close(fig)
        print(rows[-1], flush=True)
    ev = ev.merge(pd.DataFrame(rows), on='eventid')
    ev.to_csv(os.path.join(OUT, 'detections.csv'), index=False)
    ev = ev[ev.det_ok].assign(type='snow avalanche', otherdataquality1to5=np.nan, locuncertKm=np.nan,
                              topLat=np.nan, topLon=np.nan, toeLat=np.nan, toeLon=np.nan)
    ev.to_csv(os.path.join(OUT, 'events.csv'), index=False)
    print(len(ev), 'accepted:', ' '.join(ev.eventid))


if __name__ == '__main__':
    main()
