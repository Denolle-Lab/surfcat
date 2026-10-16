"""Compare AmpLoc window lengths (5, 10, 15, 20, 30 s) on the Mount Rainier ESEC events.

Inputs: data/esec_loc/amploc_snr[_w<sec>]/windows.csv from
    python scripts/esec_amploc_snr.py --csv data/esec_loc/amploc_win/amploc_w<sec>.csv --tag w<sec>
(15 s = the original run, data/esec_loc/amploc_snr/). Each has every window refit unweighted
('none' = AmpLoc) and SNR-weighted ('lnsnr', 'lnsnr_valid', ...).

Per window length and scheme, over events located by every window length:
  err_max     km from ESEC of the strongest window (AmpLoc's event location)
  err_first   km from ESEC of the first window whose median SNR >= 2 (earliest clear signal)
  drift       farthest located window after the strongest one, km from it
  sig_frac    share of windows with >= 5 stations at SNR >= 2
Out: data/esec_loc/amploc_win/compare.csv, track_176.csv
"""
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
WINS = [5, 10, 15, 20, 30]


def load(w):
    p = os.path.join(OUT, 'amploc_snr' if w == 15 else f'amploc_snr_w{w}', 'windows.csv')
    return pd.read_csv(p).assign(win_s=w) if os.path.exists(p) else None


def per_event(d):
    rows = []
    for (eid, sc), g in d.groupby(['eventid', 'scheme']):
        g = g.sort_values('t_start')
        m = g.loc[g.amp.idxmax()]
        later = g[(g.t_start > m.t_start) & g.x.notna()]
        clear = g[(g.med_snr >= 2) & g.x.notna()]
        rows.append(dict(eventid=eid, scheme=sc, err_max=m.get('err_km', np.nan), t_max=m.t_start,
                         err_first=clear.err_km.iloc[0] if len(clear) else np.nan,
                         drift=float(np.hypot(later.x - m.x, later.y - m.y).max()) if len(later) and pd.notna(m.x) else np.nan,
                         n_win=len(g), n_located=int(g.x.notna().sum()), sig_frac=float((g.n_weighted >= 5).mean()) if sc == 'gate2' else np.nan))
    return pd.DataFrame(rows)


def main():
    D = {w: load(w) for w in WINS}
    D = {w: d for w, d in D.items() if d is not None}
    print('window lengths with results:', list(D))
    E = pd.concat([per_event(d).assign(win_s=w) for w, d in D.items()])
    common = set.intersection(*[set(E[(E.win_s == w) & (E.scheme == 'none') & E.err_max.notna()].eventid) for w in D])
    E = E[E.eventid.isin(common)]
    rows = []
    for (w, sc), g in E.groupby(['win_s', 'scheme']):
        rows.append(dict(win_s=w, scheme=sc, n_events=len(g), err_max=g.err_max.median(), err_first=g.err_first.median(),
                         n_first=int(g.err_first.notna().sum()), drift=g.drift.median(), within3=float((g.err_max <= 3).mean()),
                         t_max=g.t_max.median()))
    C = pd.DataFrame(rows)
    sig = E[E.scheme == 'gate2'].groupby('win_s').sig_frac.mean().rename('sig_frac')
    C = C.merge(sig, on='win_s', how='left')
    C.to_csv(os.path.join(OUT, 'amploc_win', 'compare.csv'), index=False)
    pd.set_option('display.width', 200)
    print(f'\n{len(common)} events located by every window length (medians):')
    for sc in ['none', 'lnsnr', 'lnsnr_valid']:
        print(f'\n-- {sc}')
        print(C[C.scheme == sc].set_index('win_s')[['n_events', 'err_max', 'within3', 'err_first', 'n_first', 'drift', 't_max', 'sig_frac']].round(2).to_string())
    T = pd.concat([d[(d.eventid == 176) & d.scheme.isin(['none', 'lnsnr'])][['win_s', 'scheme', 't_start', 'med_snr', 'n_weighted', 'err_km', 'x', 'y']]
                   for d in D.values()])
    T.to_csv(os.path.join(OUT, 'amploc_win', 'track_176.csv'), index=False)
    print('\nESEC 176, km from ESEC by window start (unweighted | lnsnr):')
    for w in D:
        t = T[(T.win_s == w)].pivot_table(index='t_start', columns='scheme', values='err_km')
        print(f'  {w:2d} s: ' + '  '.join(f'{ts:+.0f}s {r.none:.1f}|{r.lnsnr:.1f}' for ts, r in t.iterrows() if pd.notna(r.get('none'))))


if __name__ == '__main__':
    main()
