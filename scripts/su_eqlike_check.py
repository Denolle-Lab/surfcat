"""Physical + QuakeXNet check of the 5 eq-like dev misses (HF diag).

For each of the 4 source events (all of their dev traces, not only the 5):
  - pick moveout across stations (pick time vs station distance)
  - waveform shape on 1-20 Hz envelope: rise time (pick -> peak), decay time
    (peak -> 1/e of peak above noise), log-envelope decay linearity (triangular
    in log = earthquake-like exponential coda)
  - frequency: dominant + centroid in first 3 s after pick vs 10-20 s later
  - second arrival (S) search: STA/LTA on horizontals (Z if 1-comp) 1-25 s
    after P, and the catalogue S picks from su_picks.txt
  - QuakeXNet (2D, PNW classifier) probabilities via SeisBench annotate,
    100 s windows stride 10 s; reports windows whose first 10-40 s contain
    the pick. 1-comp EH traces have Z copied to E and N (out of training domain).
Control: same QuakeXNet numbers on random su dev traces the picker hits.

Outputs: data/qc/eqlike_check/{traces,quakexnet_control}.csv, figures/*.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import obspy
import torch
from obspy.signal.trigger import classic_sta_lta
from scipy import signal

QXN_DIR = Path.home() / "PNW_Seismic_Event_Classification/deep_learning"
sys.path.insert(0, str(QXN_DIR))
from classifier import QuakeXNet  # noqa: E402

ROOT = Path.home() / "surfcat"
DATA = ROOT / "data/su_picker_v1"
OUT = ROOT / "data/qc/eqlike_check"
FIG = OUT / "figures"
SU_PICKS = Path.home() / "surface_events/data/events/su_picks.txt"
FS = 100.0
PICK = 18000
TARGET = ["bucket9$65,:3,:60000", "bucket9$504,:3,:60000", "bucket9$555,:3,:60000",
          "bucket13$76,:3,:60000", "bucket13$77,:3,:60000"]
MODELS = {
    "qxn_esec_exp": QXN_DIR / "trained_models/best_model_new_augmented_esec_exp_QuakeXNet_2d.pth",
    "qxn_base": QXN_DIR / "trained_models/best_model_QuakeXNet_2d.pth",
}


def load_trace(h5, name):
    bucket, rest = name.split("$")
    idx = int(rest.split(",")[0])
    return np.asarray(h5["data"][bucket][idx], dtype=np.float64)  # (3, N) ZNE


def to_comps(wf, r):
    """HDF5 rows are always ZNE (missing comps zero-filled); keep present ones."""
    comps = [c for c in "ZNE" if c in str(r.trace_components)]
    return wf[["ZNE".index(c) for c in comps]], comps


def bp(x, lo=1.0, hi=20.0):
    sos = signal.butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, signal.detrend(x))


def envelope(x, smooth_s=0.5):
    e = np.abs(signal.hilbert(x))
    k = int(smooth_s * FS)
    return np.convolve(e, np.ones(k) / k, mode="same")


def shape_features(z):
    x = bp(z)
    env = envelope(x)
    noise = np.median(env[PICK - 30 * 100:PICK - 2 * 100])
    seg = env[PICK - 100:PICK + 60 * 100]
    ipk = int(np.argmax(seg)) - 100
    peak = env[PICK + ipk]
    snr_db = 20 * np.log10(peak / noise)
    # decay: first time after peak the envelope falls to noise + (peak-noise)/e
    lvl = noise + (peak - noise) / np.e
    after = env[PICK + ipk:PICK + 120 * 100]
    below = np.where(after < lvl)[0]
    decay_s = below[0] / FS if len(below) else np.nan
    # log-envelope linearity from peak until envelope reaches 2x noise
    end = np.where(after < 2 * noise)[0]
    end = end[0] if len(end) else len(after)
    r2 = np.nan
    if end > 2 * FS:
        t = np.arange(end) / FS
        y = np.log(after[:end])
        A = np.vstack([t, np.ones_like(t)]).T
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - res[0] / np.sum((y - y.mean()) ** 2) if len(res) else np.nan
    return dict(snr_env_db=snr_db, rise_s=ipk / FS, decay_s=decay_s,
                rise_decay_ratio=(ipk / FS) / decay_s if decay_s else np.nan,
                coda_s=end / FS, logenv_linear_r2=r2)


def spec_features(z):
    x = signal.detrend(z)

    def dom_cent(a, b):
        f, p = signal.welch(x[PICK + a * 100:PICK + b * 100], fs=FS, nperseg=256)
        m = (f >= 1) & (f <= 25)
        return f[m][np.argmax(p[m])], np.sum(f[m] * p[m]) / np.sum(p[m])

    d0, c0 = dom_cent(0, 3)
    d1, c1 = dom_cent(10, 20)
    return dict(dom_0_3s=d0, cent_0_3s=c0, dom_10_20s=d1, cent_10_20s=c1,
                cent_drop=c0 - c1)


def s_search(wf, comps):
    """Largest STA/LTA trigger 1-25 s after P on horizontals (or Z)."""
    use = [i for i, c in enumerate(comps) if c in "NE12"] or [comps.index("Z")]
    best = (0.0, np.nan)
    for i in use:
        x = bp(wf[i])
        r = classic_sta_lta(x, int(0.3 * FS), int(3 * FS))
        w = r[PICK + 100:PICK + 2500]
        j = int(np.argmax(w))
        if w[j] > best[0]:
            best = (float(w[j]), (j + 100) / FS)
    return dict(s_stalta_max=best[0], s_minus_p_s=best[1])


def qxn_probs(models, wf, comps, start):
    st = obspy.Stream()
    zi = comps.index("Z")
    for c in "ENZ":
        i = comps.index(c) if c in comps else zi
        tr = obspy.Trace(wf[i].astype(np.float32))
        tr.stats.sampling_rate = FS
        tr.stats.starttime = start
        tr.stats.network, tr.stats.station, tr.stats.channel = "XX", "STA", "HH" + c
        st += tr
    pick_t = start + PICK / FS
    out = {}
    for key, m in models.items():
        ann = m.annotate(st.copy(), stride=500)
        # point output at pred_sample: annotation time = window start + 19/50 s
        res = {}
        for lab in ["eq", "px", "no", "su"]:
            a = ann.select(channel=f"QuakeXNet_{lab}")[0]
            t0 = np.array([a.stats.starttime + i * a.stats.delta for i in range(a.stats.npts)])
            wstart = np.array([float(t - 19 / 50) for t in t0])
            lead = float(pick_t) - wstart
            sel = (lead >= 10) & (lead <= 40)
            res[lab] = float(np.mean(a.data[sel])) if sel.any() else np.nan
        tot = sum(res.values())
        for lab, v in res.items():
            out[f"{key}_{lab}"] = v / tot if tot else np.nan
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    meta = pd.read_csv(DATA / "metadata.csv")
    models = {}
    for k, p in MODELS.items():
        m = QuakeXNet()
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        models[k] = m

    tgt = meta[meta.trace_name.isin(TARGET)]
    ev_rows = meta[meta.source_id.isin(tgt.source_id.unique())].copy()

    sp = pd.read_csv(SU_PICKS, sep="|", skipinitialspace=True)
    sp.columns = [c.strip() for c in sp.columns]
    for c in sp.columns:
        if sp[c].dtype == object:
            sp[c] = sp[c].str.strip()
    sp = sp[sp.orid.isin(ev_rows.source_id.unique())]

    rows = []
    with h5py.File(DATA / "waveforms.hdf5", "r") as h5:
        for _, r in ev_rows.iterrows():
            wf = load_trace(h5, r.trace_name)
            wf, comps = to_comps(wf, r)
            z = wf[comps.index("Z")]
            d = dict(trace_name=r.trace_name, source_id=r.source_id, evid=r.source_evid,
                     volcano=r.source_volcano, station=f"{r.station_network_code}.{r.station_code}",
                     channel=r.station_channel_code, n_comp=len(comps),
                     pick_time=r.trace_first_arrival_time, is_target=r.trace_name in TARGET)
            cat_s = sp[(sp.sta == r.station_code) & (sp.iphase == "S")]
            d["catalog_S_minus_P_s"] = (
                (pd.to_datetime(cat_s.date.iloc[0]) - pd.to_datetime(r.trace_first_arrival_time)).total_seconds()
                if len(cat_s) else np.nan)
            d.update(shape_features(z))
            d.update(spec_features(z))
            d.update(s_search(wf, comps))
            d.update(qxn_probs(models, wf, comps, obspy.UTCDateTime(r.trace_start_time)))
            rows.append(d)
            np.save(OUT / f"wf_{r.trace_name.split(',')[0].replace('$', '_')}.npy", wf.astype(np.float32))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "traces.csv", index=False)
    print(df.to_string())

    # control: random dev su traces hit by both seeds (from HF diag)
    hf = pd.read_csv(ROOT / "data/qc/hf_diag/traces.csv")
    ctl = hf[hf.hit_both].sample(80, random_state=0)
    crow = []
    with h5py.File(DATA / "waveforms.hdf5", "r") as h5:
        for _, h in ctl.iterrows():
            r = meta[meta.trace_name == h.trace_name].iloc[0]
            wf = load_trace(h5, r.trace_name)
            wf, comps = to_comps(wf, r)
            d = dict(trace_name=r.trace_name, n_comp=len(comps), band=h.band)
            d.update(qxn_probs(models, wf, comps, obspy.UTCDateTime(r.trace_start_time)))
            crow.append(d)
    c = pd.DataFrame(crow)
    c.to_csv(OUT / "quakexnet_control.csv", index=False)
    for k in MODELS:
        cols = [f"{k}_{l}" for l in ["eq", "px", "no", "su"]]
        c["argmax"] = c[cols].idxmax(axis=1).str.replace(f"{k}_", "")
        print(k, "control argmax by n_comp:\n", c.groupby("n_comp").argmax.value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
