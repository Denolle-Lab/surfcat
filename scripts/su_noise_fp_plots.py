"""Plot the dev noise windows the v1 pickers trigger on (from su_noise_fp_catalog.py).

Per window: Z/N/E 1-20 Hz, Z spectrogram, P probability of both best-F1 models,
with the gaussian pick marked.
Output: data/qc/noise_fp/png/*.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt, spectrogram

from surfcat.pick import augment as A
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.train import RUNS
from surfcat.pick.training_set import REPO, load_dataset

OUT = os.path.join(REPO, 'data', 'qc', 'noise_fp')

df = pd.read_csv(os.path.join(OUT, 'noise_windows.csv'))
df = df[df.gaussian_fp | df.triangle_fp]
data = load_dataset()
pipe = A.build_pipeline(data, 'dev', A.load_config(os.path.join(RUNS, 'v1_gaussian',
                                                               'su_picker_augment.yaml')))
models = {r: SuSpecPicker.load(os.path.join(RUNS, f'v1_{r}', 'best_f1')).eval()
          for r in ('gaussian', 'triangle')}
pos = {n: i for i, n in enumerate(data.metadata.trace_name)}
sos = butter(4, [1, 20], 'bandpass', fs=100, output='sos')
os.makedirs(os.path.join(OUT, 'png'), exist_ok=True)
for _, r in df.iterrows():
    state = {'X': data.get_sample(pos[r.trace_name])}
    for step in pipe:
        step(state)
    x = state['X'][0]
    t = np.arange(x.shape[-1]) / 100
    fig, ax = plt.subplots(5, 1, figsize=(11, 9), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1, 1, 1.4, 1]))
    for k, comp in enumerate('ZNE'):
        if x[k].std() > 0:
            ax[k].plot(t, sosfiltfilt(sos, x[k]), 'k', lw=0.4)
        ax[k].set_ylabel(f'{comp} 1-20 Hz')
    f, ts, S = spectrogram(x[0], fs=100, nperseg=128, noverlap=118)
    ax[3].pcolormesh(ts, f, 10 * np.log10(S + 1e-12), shading='auto', cmap='magma')
    ax[3].set_ylim(1, 20)
    ax[3].set_ylabel('Z, Hz')
    with torch.no_grad():
        for name, m in models.items():
            ax[4].plot(t, m(torch.from_numpy(x[None]))[0, 0].numpy(), label=name)
    pick = r.gaussian_at / 100
    for a in ax:
        a.axvline(pick, color='tab:red', ls=':', lw=1)
    ax[4].axhline(0.3, color='gray', ls='--', lw=0.8)
    ax[4].set_ylim(0, 1)
    ax[4].set_ylabel('P prob')
    ax[4].set_xlabel('s from window start (red: gaussian pick)')
    ax[4].legend(loc='upper left')
    ax[0].set_title(f'{r.station_network_code}.{r.station_code}.{r.station_channel_code}  '
                    f'{r.win_t0[:19]}  ({r.source_volcano})')
    fig.tight_layout()
    tag = f'{r.station_code}_{r.win_t0[:19].replace(":", "")}'
    fig.savefig(os.path.join(OUT, 'png', f'{tag}.png'), dpi=90)
    plt.close(fig)
print(len(df), 'plots')
