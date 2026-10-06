"""Dev comparison: EqOverlay noise cap (v2cap/v4cap) against the uncapped runs (v2/v4).

Same stitching, tolerance and pick spacing as every dev number on the
dashboard.  Two-class runs are scored on P alone; three-class runs with and
without the E veto (E >= 0.5 within +-3 s).  Per-trace hits are kept so the
recall difference gets a paired bootstrap over events.

    python scripts/su_eqcap_compare.py
Writes data/qc/eqcap/{sweep,traces,summary}.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su_eq_like import clip_pe  # noqa: E402
from su_threshold_sweep import score  # noqa: E402
from surfcat.pick import augment as A  # noqa: E402
from surfcat.pick.eq_bank import load_bank  # noqa: E402
from surfcat.pick.evaluate import RUNS, SR, clip_probability, other_arrivals, picks  # noqa: E402
from surfcat.pick.model import SuSpecPicker  # noqa: E402
from surfcat.pick.training_set import REPO, load_dataset  # noqa: E402

OUT = os.path.join(REPO, 'data', 'qc', 'eqcap')
PAIRS = [('v2_eq_gaussian', 'v2cap_eq_gaussian'), ('v4_eqclass_gaussian', 'v4cap_eqclass_gaussian')]
THS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
THR, VETO = 0.4, 0.5


def vet(pe, v):
    if v is None:
        return pe[0]
    return np.where(maximum_filter1d(pe[1], size=int(6 * SR) + 1) >= v, 0.0, pe[0])


def main():
    dev = 'cuda'
    os.makedirs(OUT, exist_ok=True)
    data = load_dataset(cache='full')
    meta = data.metadata
    idx = meta.index[meta.split == 'dev'].to_numpy()
    aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
    eq_idx = bank.metadata.index[bank.metadata.split == 'dev'].to_numpy()
    cfg = A.load_config(os.path.join(REPO, 'config', 'su_picker_model.yaml'))['eval']
    tol, sep = cfg['tolerance_s'] * SR, 5 * SR
    su_x = [data.get_sample(int(i)) for i in idx]
    eq_x = [bank.get_sample(int(i)) for i in eq_idx]
    sweep, traces = [], []
    for run in sorted({r for p in PAIRS for r in p}):
        model = SuSpecPicker.load(os.path.join(RUNS, run, 'best')).to(dev).eval()
        three = model.n_classes == 3 if hasattr(model, 'n_classes') else run.startswith('v4')
        f = (lambda x: clip_pe(model, x, dev)) if three else (lambda x: clip_probability(model, x, dev)[None])
        su = [(f(x), float(m['trace_first_arrival_sample']),
               np.concatenate([[float(m['trace_first_arrival_sample'])], other_arrivals(m['trace_other_arrival_samples'])]))
              for x, m in su_x]
        eq = [(f(x), float(m['trace_p_arrival_sample'])) for x, m in eq_x]
        for v in ([None, VETO] if three else [None]):
            name = f'{run}' + (f'_veto{v}' if v is not None else '')
            sweep += score(name, 'best', [(vet(p, v), a, b) for p, a, b in su], [(vet(p, v), b) for p, b in eq],
                           THS, tol, sep)
            if (v is None) != three:      # operating point: v2 runs P-only, v4 runs with veto
                for (p, first, _), i in zip(su, idx):
                    at = picks(vet(p, v), THR, sep)
                    d = np.abs(at - first)
                    traces.append(dict(run=run, i=int(i), event=meta.loc[i, 'source_id'],
                                       volcano=meta.loc[i, 'source_volcano'],
                                       hit=bool((d <= tol).any()), err_s=d.min() / SR if (d <= tol).any() else np.nan))
        pd.DataFrame(sweep).to_csv(os.path.join(OUT, 'sweep.csv'), index=False)
    t = pd.DataFrame(traces)
    t.to_csv(os.path.join(OUT, 'traces.csv'), index=False)
    sw = pd.DataFrame(sweep)
    rng = np.random.default_rng(0)
    rows = []
    for base, cap in PAIRS:
        a = t[t.run == base].set_index('i')
        b = t[t.run == cap].set_index('i').loc[a.index]
        diff = (b.hit.astype(int) - a.hit.astype(int)).groupby(a.event).agg(['sum', 'count'])
        ev = diff.index.to_numpy()
        boots = []
        for _ in range(2000):
            s = diff.loc[rng.choice(ev, ev.size)]
            boots.append(s['sum'].sum() / s['count'].sum())
        nb = base + ('_veto0.5' if base.startswith('v4') else '')
        nc = cap + ('_veto0.5' if cap.startswith('v4') else '')
        ra = sw[(sw.run == nb) & (sw.threshold == THR)].iloc[0]
        rb = sw[(sw.run == nc) & (sw.threshold == THR)].iloc[0]
        rows.append(dict(base=nb, cap=nc, recall_base=ra.recall, recall_cap=rb.recall,
                         d_recall=rb.recall - ra.recall, d_lo=np.percentile(boots, 2.5), d_hi=np.percentile(boots, 97.5),
                         gained=int((~a.hit & b.hit).sum()), lost=int((a.hit & ~b.hit).sum()),
                         mae_base=ra.mae_s, mae_cap=rb.mae_s, fp_h_base=ra.pre_fp_per_hr, fp_h_cap=rb.pre_fp_per_hr,
                         eq_fp_base=ra.eq_fp, eq_fp_cap=rb.eq_fp))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
