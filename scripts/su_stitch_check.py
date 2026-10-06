"""Choose the clip-stitching stride / edge on dev (locked v4: P thr 0.4, E veto 0.5).

Every su pick sits at 180 s in its clip, which is a window start on the old
60 s / 2 s-edge grid, so the old numbers depend on where the grid falls.  For
each (stride, edge) score dev at two grid offsets: a good setting gives the
same numbers at both (pick position relative to the grid no longer matters).

Out: data/qc/v4_eval/stitch_check.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_v4_eval import OUT, RUN, CKPT, THR, TOL, MIN_SEP, vet
from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, clip_stitch, other_arrivals, picks
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset

# (stride_s, edge_s, offsets_s)
CONFIGS = [(60, 2, (0, 30)), (60, 20, (0, 30)), (30, 2, (0, 15)), (30, 10, (0, 15)),
           (30, 20, (0, 15)), (20, 10, (0, 10)), (15, 20, (0, 7))]


def score_su(pe, m):
    p = vet(pe)
    at = picks(p, THR, MIN_SEP)
    f = float(m['trace_first_arrival_sample'])
    arr = np.concatenate([[f], other_arrivals(m['trace_other_arrival_samples'])])
    near_any = np.array([np.abs(arr - a).min() <= TOL for a in at], dtype=bool)
    d = at - f
    close = np.abs(d) <= TOL
    return dict(hit=bool(close.any()),
                err=float(d[close][np.abs(d[close]).argmin()] / SR) if close.any() else np.nan,
                pre_fp=int(((~near_any) & (at < f - TOL)).sum()), pre_s=max(f - TOL, 0) / SR)


def main():
    dev = 'cuda'
    model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to(dev).eval()
    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split == 'dev'].to_numpy()
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    eq_idx = bank.metadata.index[bank.metadata.split == 'dev'].to_numpy()
    su = [data.get_sample(int(i)) for i in idx]
    eq = [bank.get_sample(int(i))[0] for i in eq_idx]
    print(f'dev {len(su)} traces, eq dev {len(eq)}', flush=True)

    rows = []
    for stride_s, edge_s, offsets in CONFIGS:
        for off_s in offsets:
            kw = dict(classes=(0, 2), stride=stride_s * SR, edge=edge_s * SR, offset=off_s * SR)
            t = pd.DataFrame([score_su(clip_stitch(model, x, dev, **kw), m) for x, m in su])
            eq_fp = np.mean([len(picks(vet(clip_stitch(model, x, dev, **kw)), THR, MIN_SEP)) > 0
                             for x in eq])
            r = dict(stride_s=stride_s, edge_s=edge_s, offset_s=off_s, recall=t.hit.mean(),
                     mae_s=t.err.abs().mean(), pre_fp_per_hr=t.pre_fp.sum() / (t.pre_s.sum() / 3600),
                     eq_fp=eq_fp)
            rows.append(r)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, 'stitch_check.csv'), index=False)
    print(out.round(4).to_string())


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    main()
