"""How much EqOverlay's earthquake clip raises the noise floor under the su onset.

The overlay adds a whole bank clip, pre-P noise included, scaled so its P
coda has amp_ratio x the su onset amplitude.  A noisy clip scaled up raises
the window's noise and can bury the labelled su onset.  This runs the real
training steps (CollectArrivals -> OnsetWindow -> EqOverlay) on train traces
and reports, in 1-20 Hz on Z:
    rise_db  noise-floor increase from the clip's scaled pre-P noise
    snr0/1   su SNR (10 s after the onset / noise before it) before / after

    python scripts/su_eq_overlay_noise.py [--max-noise-ratio 1.0] [--n 3000]
Writes data/qc/eq_overlay_noise[_cap<r>].csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
import yaml

from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.training_set import load_dataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = A.SR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-noise-ratio', type=float)
    ap.add_argument('--n', type=int, default=3000)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(REPO, 'config', 'su_picker_augment.yaml')))
    eq, w = cfg['augment']['earthquake'], cfg['window']
    rng = np.random.default_rng(0)
    data = load_dataset()
    bank = load_bank(os.path.join(REPO, eq['bank']))
    by_sta = A.eq_bank_by_station(bank.metadata, 'train')
    win = [A.CollectArrivals(), A.OnsetWindow(int(w['length_s'] * SR), int(w['margin_s'] * SR),
                                              p_noise=0, rng=rng)]
    ov = A.EqOverlay(bank, by_sta, p=1.0, amp_ratio=tuple(eq['amp_ratio']), guard_s=eq['guard_s'],
                     rng=rng, max_noise_ratio=args.max_noise_ratio)
    meta = data.metadata
    train = meta.index[meta.split == 'train'].to_numpy()
    rows = []
    while len(rows) < args.n:
        i = int(rng.choice(train))
        x, m = data.get_sample(i)
        s = {'X': (x, dict(m))}
        for f in win:
            f(s)
        x0, md = s['X'][0].copy(), s['X'][1]
        if md[A.ARR].size == 0:
            continue
        ov(s)
        if 'eq_overlay' not in md.get(A.AUGS, ()):
            continue
        onset = int(md[A.ARR].min())
        su_noise = A.noise_floor(x0[0], onset)
        added = s['X'][0][0] - x0[0]
        k = md['_eq_k']
        # the clip's own pre-P noise as it landed in the window (needs >= 10 s before its P)
        eq_noise = A.band_rms(added[:k - int(2 * SR)]) if k > int(12 * SR) else np.nan
        sig = A.band_rms(x0[0, onset:onset + int(10 * SR)])
        if su_noise == 0 or sig == 0:
            continue
        r2 = (eq_noise / su_noise) ** 2
        rows.append(dict(trace=i, ratio=md['_eq_ratio'], capped=md.get('_eq_capped', False),
                         rise_db=10 * np.log10(1 + r2), snr0=20 * np.log10(sig / su_noise),
                         snr1=10 * np.log10((sig ** 2 + eq_noise ** 2) / (su_noise ** 2 + eq_noise ** 2))))
    d = pd.DataFrame(rows)
    tag = '' if args.max_noise_ratio is None else f'_cap{args.max_noise_ratio:g}'
    out = os.path.join(REPO, 'data', 'qc', f'eq_overlay_noise{tag}.csv')
    d.to_csv(out, index=False)
    v = d.dropna(subset=['rise_db'])
    print(f'cap {args.max_noise_ratio}: {len(d)} overlays, {len(v)} with >=10 s of clip noise before its P; '
          f'capped {d.capped.mean():.2f}')
    print('rise dB median/90/99:', v.rise_db.quantile([.5, .9, .99]).round(1).tolist(),
          ' >3 dB', round((v.rise_db > 3).mean(), 3), ' >6 dB', round((v.rise_db > 6).mean(), 3))
    print('su SNR median before/after:', round(v.snr0.median(), 1), round(v.snr1.median(), 1),
          ' buried (<3 dB) before/after:', round((v.snr0 < 3).mean(), 3), round((v.snr1 < 3).mean(), 3))
    print('->', out)


if __name__ == '__main__':
    main()
