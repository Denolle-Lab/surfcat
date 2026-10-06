"""Flag su traces that a 3-class picker (P, noise, E) calls earthquake-like.

For every train/dev su trace (never test), the stitched P and E probabilities
are computed over the whole 600 s clip.  A trace is flagged when the highest
E probability near the analyst onset (onset - 2 s to onset + 5 s) is at least
--min-e.  Train traces were labelled su during training, so a flag there means
the model still finds them earthquake-like despite the label.

Output (data/qc/eq_like/):
  eq_like.csv            one row per trace: e_near, p_near, flag, ...
  flagged/*.png          the --n-plots highest-e_near flagged traces
  examples_eq/*.png      a few earthquake-bank dev clips, same layout, for comparison

Usage:  python scripts/su_eq_like.py --run v4_eqclass_gaussian
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.signal import butter, sosfiltfilt, spectrogram  # noqa: E402

from surfcat.pick.eq_bank import load_bank  # noqa: E402
from surfcat.pick import augment as A  # noqa: E402
from surfcat.pick.evaluate import RUNS, SR, clip_stitch  # noqa: E402
from surfcat.pick.model import SuSpecPicker  # noqa: E402
from surfcat.pick.training_set import REPO, load_dataset  # noqa: E402

OUT = os.path.join(REPO, 'data', 'qc', 'eq_like')
def safe(name):
    return name.replace('$', '_').replace(',:', '_')


SOS = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')


@torch.no_grad()
def clip_pe(model, x, device, **kw):
    """Stitched (P, E) probabilities, each (n,), for one (3, n) clip."""
    return clip_stitch(model, x, device, classes=(0, 2), **kw)


def plot(x, pe, onset, title, path, pre_s=20, post_s=60):
    a, b = max(int(onset - pre_s * SR), 0), min(int(onset + post_s * SR), x.shape[-1])
    t = (np.arange(a, b) - onset) / SR
    z = sosfiltfilt(SOS, x[0].astype(float))[a:b]
    fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.2, 1.4, 0.8]))
    ax[0].plot(t, z, 'k', lw=0.5)
    ax[0].set_ylabel('Z 1-20 Hz')
    f, ts, sxx = spectrogram(x[0, a:b].astype(float), fs=SR, nperseg=128, noverlap=118)
    keep = (f >= 0.5) & (f <= 45)
    ax[1].pcolormesh(ts + t[0], f[keep], 10 * np.log10(sxx[keep] + 1e-12), shading='auto',
                     cmap='magma')
    ax[1].axhline(20, color='w', lw=0.6, ls='--')
    ax[1].set_ylabel('Hz (model sees 1-20)')
    ax[2].plot(t, pe[0, a:b], color='#2f62b8', label='su onset (P)')
    ax[2].plot(t, pe[1, a:b], color='#c2621b', label='earthquake (E)')
    ax[2].set_ylim(0, 1.02)
    ax[2].legend(loc='upper right', fontsize=8)
    ax[2].set_xlabel('s from analyst onset' if 'eq bank' not in title else 's from earthquake P')
    for a_ in ax:
        a_.axvline(0, color='r', lw=0.8)
    ax[0].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--min-e', type=float, default=0.5)
    ap.add_argument('--n-plots', type=int, default=60)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SuSpecPicker.load(os.path.join(RUNS, args.run, args.ckpt)).to(device).eval()
    assert model.n_classes == 3, 'needs a 3-class model (--eq-class)'
    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split.isin(['train', 'dev'])].to_numpy()
    os.makedirs(os.path.join(OUT, 'flagged'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'examples_eq'), exist_ok=True)

    rows, keep = [], {}
    for j, i in enumerate(idx):
        x, m = data.get_sample(int(i))
        on = int(m['trace_first_arrival_sample'])
        pe = clip_pe(model, x, device)
        a, b = max(on - 2 * SR, 0), on + 5 * SR
        rows.append(dict(trace_name=m['trace_name'], split=m['split'], volcano=m['source_volcano'],
                         station=f"{m['station_network_code']}.{m['station_code']}",
                         channel=m.get('station_channel_code', ''),
                         n_comp=int(m['trace_n_components']), onset_time=m.get('trace_first_arrival_time', ''),
                         e_near=float(pe[1, a:b].max()), p_near=float(pe[0, a:b].max()),
                         e_clip=float(pe[1].max())))
        keep[m['trace_name']] = int(i)
        if j % 1000 == 0:
            print(j, len(idx), flush=True)
    df = pd.DataFrame(rows)
    df['flag'] = df.e_near >= args.min_e
    df.to_csv(os.path.join(OUT, 'eq_like.csv'), index=False)
    print(df.groupby('split').flag.agg(['sum', 'mean']))
    print(df[df.flag].groupby('volcano').size().sort_values(ascending=False))

    for _, r in df[df.flag].sort_values('e_near', ascending=False).head(args.n_plots).iterrows():
        x, m = data.get_sample(keep[r.trace_name])
        pe = clip_pe(model, x, device)
        title = (f"{r.trace_name}  {r.station} {r.volcano} ({r.split})  "
                 f"E near onset {r.e_near:.2f}  P {r.p_near:.2f}")
        plot(x, pe, int(m['trace_first_arrival_sample']), title,
             os.path.join(OUT, 'flagged', f"{r.e_near:.3f}_{safe(r.trace_name)}.png"))

    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    bm = bank.metadata
    rng = np.random.default_rng(0)
    for i in rng.choice(bm.index[bm.split == 'dev'].to_numpy(), 6, replace=False):
        x, m = bank.get_sample(int(i))
        pe = clip_pe(model, x, device)
        name = m.get('trace_name', str(i))
        plot(x, pe, int(m['trace_p_arrival_sample']),
             f"eq bank (dev) {name}  {m['station_network_code']}.{m['station_code']}",
             os.path.join(OUT, 'examples_eq', f'{safe(name)}.png'))


if __name__ == '__main__':
    main()
