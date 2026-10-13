"""Figures for su_eqlike_check: per event, Z record section (1-20 Hz) + target spectrograms."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

OUT = Path.home() / "surfcat/data/qc/eqlike_check"
FS, PICK = 100.0, 18000
d = pd.read_csv(OUT / "traces.csv")
sos = signal.butter(4, [1, 20], btype="band", fs=FS, output="sos")
for sid, e in d.groupby("source_id"):
    e = e.sort_values("t")
    tg = e[e.is_target]
    fig, ax = plt.subplots(1 + len(tg), 1, figsize=(11, 2.2 + 0.55 * len(e) + 2.2 * len(tg)),
                           gridspec_kw={"height_ratios": [max(3, 0.55 * len(e))] + [2.2] * len(tg)})
    ax = np.atleast_1d(ax)
    t0 = pd.to_datetime(e.pick_time).min()
    for k, (_, r) in enumerate(e.iterrows()):
        wf = np.load(OUT / f"wf_{r.trace_name.split(',')[0].replace('$', '_')}.npy")
        x = signal.sosfiltfilt(sos, signal.detrend(wf[0]))
        lag = (pd.to_datetime(r.pick_time) - t0).total_seconds()
        i0 = PICK - int((10 + lag) * FS)
        seg = x[i0:i0 + int(80 * FS)]
        t = np.arange(len(seg)) / FS - 10
        ax[0].plot(t, k + 0.45 * seg / np.abs(seg).max(), lw=0.5, color="C3" if r.is_target else "k")
        ax[0].plot([lag, lag], [k - .45, k + .45], color="C0", lw=1.2)
        if not np.isnan(r.catalog_S_minus_P_s):
            ax[0].plot([lag + r.catalog_S_minus_P_s] * 2, [k - .45, k + .45], color="C2", lw=1.2)
        ax[0].text(70.5, k, f"{r.station} {r.channel} QXN eq{r.qxn_esec_exp_eq:.2f} px{r.qxn_esec_exp_px:.2f} su{r.qxn_esec_exp_su:.2f}",
                   fontsize=7, va="center")
    ax[0].set_xlim(-10, 100); ax[0].set_yticks([])
    ax[0].set_title(f"orid {sid} evid uw{e.evid.iloc[0]} {e.volcano.iloc[0]} {t0}  (Z 1-20 Hz, blue=P pick, green=catalog S, red=missed target)", fontsize=9)
    for j, (_, r) in enumerate(tg.iterrows()):
        wf = np.load(OUT / f"wf_{r.trace_name.split(',')[0].replace('$', '_')}.npy")
        x = signal.detrend(wf[0][PICK - 1000:PICK + 6000])
        f, tt, S = signal.spectrogram(x, fs=FS, nperseg=128, noverlap=112)
        ax[j + 1].pcolormesh(tt - 10, f, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma",
                             vmin=np.percentile(10 * np.log10(S + 1e-12), 30))
        ax[j + 1].set_ylim(0, 40); ax[j + 1].set_ylabel(f"{r.station}\nHz", fontsize=8)
    ax[-1].set_xlabel("s after first pick (spectrograms: s after own pick)")
    fig.tight_layout(); fig.savefig(OUT / f"figures/event_{sid}.png", dpi=110); plt.close(fig)
print("ok")
