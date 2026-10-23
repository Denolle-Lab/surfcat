import glob
import json, os, pandas as pd
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(f'{H}/data.json'))
Q = os.path.expanduser('~/surfcat/data/qc/v4_eval')
old = pd.read_csv(f'{Q}/grid60_old/summary.csv')
g30 = [[r.group, round(r.recall, 3), round(r.recall_lo, 3), round(r.recall_hi, 3)] for r in old.itertuples() if pd.notna(r.recall)]   # old 60 s / 2 s stitching
new = pd.read_csv(f'{Q}/summary.csv')
sc = pd.read_csv(f'{Q}/stitch_check.csv')
STITCH = [[int(r.stride_s), int(r.edge_s), int(r.offset_s), round(r.recall, 4), round(r.mae_s, 3), round(r.pre_fp_per_hr, 2), round(r.eq_fp, 3)] for r in sc.itertuples()]
mo = pd.read_csv(f'{Q}/grid60_old/misses.csv')[['trace_name', 'miss_type']]
mn = pd.read_csv(f'{Q}/misses.csv')[['trace_name', 'miss_type']]
mx = mo.merge(mn, on='trace_name', how='outer', suffixes=('_o', '_n')).fillna('hit')
MOVE = pd.crosstab(mx.miss_type_o, mx.miss_type_n).to_dict()            # {new: {old: n}}
to = pd.read_csv(f'{Q}/grid60_old/traces.csv'); tn = pd.read_csv(f'{Q}/traces.csv')
eo, en = pd.read_csv(f'{Q}/grid60_old/eq_dev.csv'), pd.read_csv(f'{Q}/eq_dev.csv')
def bf(t, e):
    out = {}
    for sp in ['dev', 'test']:
        x = t[t.split == sp]
        out[sp] = dict(recall=round(x.hit.mean(), 3), mae=round(x[x.hit].error_s.abs().mean(), 3),
                       prefp=round(x.pre_fp.sum() / (x.pre_s.sum() / 3600), 2), miss=int((~x.hit).sum()))
    out['eq_fp'] = round(e.any_pick.mean(), 3)
    return out
BEFORE_AFTER = dict(old=bf(to, eo), new=bf(tn, en))
sw = pd.read_csv(os.path.expanduser('~/surfcat/data/qc/threshold_sweep/dev_sweep.csv'))
SW = {r: [[round(a.threshold, 3), round(a.recall, 3), None if pd.isna(a.mae_s) else round(a.mae_s, 3), round(a.pre_fp_per_hr, 2), round(a.eq_fp, 3)] for a in g.sort_values('threshold').itertuples()] for r, g in sw.groupby('run')}
v = pd.read_csv(os.path.expanduser('~/surfcat/data/qc/threshold_sweep/dev_sweep_v4_veto.csv'))
VETO = {r: [[round(a.threshold, 3), round(a.recall, 3), round(a.pre_fp_per_hr, 2), round(a.eq_fp, 3)] for a in g.sort_values('threshold').itertuples()] for r, g in v.groupby('run')}
SW['v4_veto05'] = [[a.threshold, a.recall, a.mae_s, round(a.pre_fp_per_hr, 2), a.eq_fp] for a in v[v.run == 'v4_veto0.5'].sort_values('threshold').round(3).itertuples()]
FREQ = [['0–2', 333, .901], ['2–4', 896, .934], ['4–6', 490, .908], ['6–8', 221, .851], ['8–12', 199, .814], ['12–20', 80, .675], ['>20', 25, .52]]   # SNR > 10 dB, new stitching
MISSGAL = [
 ['figures/miss_silent_rem.png', 'Silent, Mt St Helens 2023', 'CC.REM BH, 1.2 km from the summit, SNR 13 dB. Background before the event is already loud at 5–20 Hz and the onset is emergent, so nothing stands out at the pick. P never passes 0.2. 12 of the 73 silent misses are on CC.REM, all in 2023.'],
 ['figures/miss_silent_rcs.png', 'Silent, confused with an earthquake', 'UW.RCS EH, Z only, SNR 21 dB. A short impulsive burst. The model splits its belief: E reaches 0.41 and P only 0.16, so neither class wins. Short, sharp su signals sit between the two classes. With the fixed stitching P rises to 0.2–0.4, a weak miss.'],
 ['figures/miss_weak.png', 'Weak', 'UW.RCM EH, Z only, SNR 22 dB. A slow emergent build-up over 10 s. P spreads into several bumps around 0.3 instead of one peak. (The jump at +2 s is the old window seam.) Still a weak miss after the fix.'],
 ['figures/miss_late.png', 'Late (old window seam)', 'UW.RCS EH, SNR 26 dB. A small precursor at the analyst pick, then the main arrival 3 s later. P jumps to 0.54 exactly at +2 s: the window that starts at the pick, firing just after its blanked edge. The fix removes that +2 s peak, but P on the true onset stays under 0.4, so this one is still missed.'],
 ['figures/miss_early.png', 'Early', 'CC.SEP BH, SNR 22 dB. The model fires 3.5 s before the analyst pick, in what looks like plain noise, and stays silent on the event itself. Still missed after the fix.'],
 ['figures/miss_eq.png', 'Called earthquake', 'CC.SEP EH, 1 km from the crater, pick quality 1.0. A sharp onset with energy up to 30 Hz and a short coda. E is 0.64 so the veto removes the pick. It could well be a small local earthquake catalogued as su.'],
 ['figures/miss_low.png', 'Low SNR', 'UW.RCS EH, SNR 3.5 dB. No clear arrival on this station; the analyst likely picked the event on other stations.'],
]
import base64, io, re
from PIL import Image
FIG = os.path.expanduser('~/surfcat/docs')
def inline_imgs(html):
    """Embed figures/*.png as JPEG data URIs (artifact viewer does not load the relative files reliably)."""
    def sub(m):
        im = Image.open(os.path.join(FIG, m.group(1))).convert('RGB'); b = io.BytesIO(); im.save(b, 'JPEG', quality=88)
        return 'src="data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode() + '"'
    return re.sub(r'src="(figures/[A-Za-z0-9_]+\.png)"', sub, html)
ec = pd.read_csv(os.path.expanduser('~/surfcat/data/qc/eqcap/sweep.csv'))
EQCAP = {r: [[round(a.threshold, 3), round(a.recall, 3), round(a.mae_s, 3), round(a.pre_fp_per_hr, 2), round(a.eq_fp, 3)] for a in g.sort_values('threshold').itertuples()] for r, g in ec.groupby('run')}
t = {r.group: [r.group, r.recall, r.recall_lo, r.recall_hi] for r in new.itertuples() if pd.notna(r.recall)}

# scratch vs init-from-v2 (Marine 2026-10-06): extra training logs + dev sweeps, seeds 0/1
for r in ['v3_ft_eqpeak01_gaussian_s1', 'v3_scratch_eqpeak01_gaussian', 'v4_eqclass_gaussian_s1', 'v4_scratch_eqclass_gaussian']:
    l = pd.read_csv(os.path.expanduser(f'~/surfcat/models/su_picker/{r}/log.csv'))
    sm = json.load(open(os.path.expanduser(f'~/surfcat/models/su_picker/{r}/summary.json')))
    D['logs'][r] = dict(best=sm['best_epoch'], rows=[[int(a.epoch), round(a.f1, 4), round(a.recall, 4), round(a.dev_loss, 5), None if pd.isna(a.eq_fp) else round(a.eq_fp, 4)] for a in l.itertuples()])
TS = os.path.expanduser('~/surfcat/data/qc/threshold_sweep')
sc = pd.concat([pd.read_csv(f'{TS}/{f}') for f in ['dev_sweep.csv', 'dev_sweep_v4_veto.csv', 'dev_sweep_v4_eqclass_gaussian_s1_veto.csv', 'dev_sweep_v4_scratch_eqclass_gaussian_veto.csv']])
sc = sc[sc.ckpt == 'best'].drop_duplicates(['run', 'threshold'])
SCR = {r: [[round(a.threshold, 3), round(a.recall, 3), round(a.mae_s, 3), round(a.pre_fp_per_hr, 2), round(a.eq_fp, 3)] for a in g.sort_values('threshold').itertuples() if pd.notna(a.mae_s)]
       for r, g in sc.groupby('run') if r in ['v2_eq_gaussian', 'v3_ft_eqpeak01_gaussian', 'v3_ft_eqpeak01_gaussian_s1', 'v3_scratch_eqpeak01_gaussian', 'v4_veto0.5', 'v4_eqclass_gaussian_s1_veto0.5', 'v4_scratch_eqclass_gaussian_veto0.5']}

# training diagnosis (Marine item 2, 2026-10-07): batch, dropout, 200 ep, seed 1, all from scratch
DG = [('v2_eq_gaussian', 'v2', 'v2 recipe', 'v3'), ('v3_scratch_eqpeak01_gaussian', 'v3 s0', 'baseline', 'v3'), ('v3s_s1', 'v3 s1', 'seed 1', 'v3'), ('v3s_ep200', 'v3 200 ep', 'cosine over 200 ep', 'v3'),
      ('v4_scratch_eqclass_gaussian', 'v4 s0', 'baseline', 'v4'), ('v4s_s1', 'v4 s1', 'seed 1', 'v4'), ('v4s_bs128', 'v4 bs128', 'batch 128, lr 1.4e-3', 'v4'), ('v4s_bs256', 'v4 bs256', 'batch 256, lr 2e-3', 'v4'),
      ('v4s_do01', 'v4 drop 0.1', 'dropout 0.1', 'v4'), ('v4s_do02', 'v4 drop 0.2', 'dropout 0.2', 'v4')]
dsw = pd.concat([pd.read_csv(f) for f in glob.glob(f'{TS}/dev_sweep*.csv') if 'grid60' not in f and 'backup' not in f])
dsw = dsw[dsw.ckpt == 'best'].drop_duplicates(['run', 'threshold'])
cl = pd.read_csv(os.path.expanduser('~/surfcat/data/qc/train_diag/clean_loss.csv')).drop_duplicates(['run', 'ckpt'], keep='last').set_index(['run', 'ckpt'])
DIAG = []
for r, lab, ch, kind in DG:
    l = pd.read_csv(os.path.expanduser(f'~/surfcat/models/su_picker/{r}/log.csv'))
    sm = json.load(open(os.path.expanduser(f'~/surfcat/models/su_picker/{r}/summary.json')))
    g = dsw[(dsw.run == (r + '_veto0.5' if kind == 'v4' and r != 'v2_eq_gaussian' else r)) & (dsw.pre_fp_per_hr <= 3)]
    a = g.loc[g.recall.idxmax()]
    jumps = float((l.dev_loss.pct_change().abs() > 0.1).mean())
    DIAG.append(dict(run=r, lab=lab, ch=ch, kind=kind, best=int(sm['best_epoch']), n=len(l), jumps=round(jumps, 2),
                     rows=[[int(x.epoch), round(x.train_loss, 5), round(x.dev_loss, 5)] for x in l.itertuples()],
                     op=[round(a.threshold, 2), round(a.recall, 3), round(a.pre_fp_per_hr, 1), round(a.eq_fp, 3), round(a.mae_s, 3)],
                     clean=[round(cl.loc[(r, 'best'), 'train_clean'], 5), round(cl.loc[(r, 'best'), 'dev'], 5)]))

# item 3 (2026-10-07): SNR / frequency of training data, spectral tilt explorer, EMA runs
Q = os.path.expanduser('~/surfcat/data/qc/train_snr')
trc, aug = pd.read_csv(f'{Q}/traces.csv'), pd.read_csv(f'{Q}/augmented.csv')
edges = list(range(-10, 52, 2))
hist = lambda v: [int(c) for c in np.histogram(np.clip(v.dropna(), -9.99, 49.99), bins=edges)[0]]
on = aug[~aug.noise_window]
v4e = pd.read_csv(os.path.expanduser('~/surfcat/data/qc/v4_eval/traces.csv')).merge(trc[['trace_name', 'dom_hz']], on='trace_name')
fb = [0, 2, 4, 6, 8, 12, 20.1]
trn = trc[trc.split == 'train']
FREQ3 = []
for lo_, hi_ in zip(fb[:-1], fb[1:]):
    g = v4e[(v4e.dom_hz > lo_) & (v4e.dom_hz <= hi_)]
    FREQ3.append([f'{lo_:g}-{min(hi_, 20):g}', len(g), round(float(g.hit.mean()), 3), round(float(((trn.dom_hz > lo_) & (trn.dom_hz <= hi_)).mean()), 3)])
SNRB = []
for lo_, hi_ in [(-50, 3), (3, 6), (6, 10), (10, 20), (20, 30), (30, 80)]:
    g = v4e[(v4e.snr_db > lo_) & (v4e.snr_db <= hi_)]
    SNRB.append([f'{max(lo_, -5)}-{min(hi_, 40)}' if lo_ > -50 else '<3', len(g), round(float(g.hit.mean()), 3)])
STEPS3 = {k: round(float(aug.steps.fillna('').str.contains(k).mean()), 3) for k in ['EventStack', 'EqNegative', 'EqOverlay', 'RealNoise', 'BandwidthSim', 'ComponentDropout', 'Gaps']}
AUG3 = dict(edges=edges, raw=hist(trn.snr_db), win_before=hist(on.snr_before_db), win=hist(on.snr_db),
            raw_med=round(float(trn.snr_db.median()), 1), win_med=round(float(on.snr_db.median()), 1),
            raw_lt6=round(float((trn.snr_db < 6).mean()), 3), win_lt6=round(float((on.snr_db < 6).mean()), 3), win_lt3=round(float((on.snr_db < 3).mean()), 3),
            noise_share=round(float(aug.noise_window.mean()), 3), n_win=len(aug), freq=FREQ3, snrb=SNRB, steps=STEPS3,
            hf_share=round(float((trn.dom_hz > 8).mean()), 3), dom_med=round(float(trn.dom_hz.median()), 1))
EMA = {}
for r in ['v4s_ema_s0', 'v4s_ema_s1']:
    l = pd.read_csv(os.path.expanduser(f'~/surfcat/models/su_picker/{r}/log.csv'))
    EMA[r] = [[int(a.epoch), round(a.train_loss, 5), round(a.dev_loss, 5), round(a.dev_loss_raw, 5)] for a in l.itertuples()]
for r in ['_broken_v4s_ema_s0']:
    l = pd.read_csv(os.path.expanduser(f'~/surfcat/models/su_picker/{r}/log.csv'))
    EMA['broken'] = [[int(a.epoch), round(a.train_loss, 5), round(a.dev_loss, 5), round(a.dev_loss_raw, 5)] for a in l.itertuples()]

# item 3 results (2026-10-07): spectral tilt / hf oversampling vs v4, dev, matched false picks
HFR = []
hfp = os.path.expanduser('~/surfcat/data/qc/hf_eval/traces.csv')
if os.path.exists(hfp):
    ht = pd.read_csv(hfp)
    HRUNS = [('v4_scratch_eqclass_gaussian', 'v4 seed 0', 'baseline', 0), ('v4s_s1', 'v4 seed 1', 'baseline', 1),
             ('v4s_tilt', 'tilt seed 0', 'tilt', 0), ('v4s_tilt_s1', 'tilt seed 1', 'tilt', 1),
             ('v4s_hfos', 'oversample >8 Hz', 'hfos', 0), ('v4s_tilt_hfos', 'tilt + oversample', 'both', 0),
             ('v4s_stretch', 'stretch seed 0', 'stretch', 0), ('v4s_stretch_s1', 'stretch seed 1', 'stretch', 1)]
    base = ht[ht.run == 'v4_scratch_eqclass_gaussian'].set_index('trace_name').hit
    def wil(k, n, z=1.96):
        p_ = k / n; c = (p_ + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return [round(c - h, 3), round(c + h, 3)]
    for r, lab, kind, seed in HRUNS:
        g = ht[ht.run == r]
        if g.empty:
            continue
        sw = pd.read_csv(f'{TS}/dev_sweep_{r}_veto.csv')
        op = sw[(sw.run == f'{r}_veto0.5') & (sw.ckpt == 'best') & (sw.threshold == g.threshold.iloc[0])].iloc[0]
        bands = []
        for lo_, hi_, name in [(0, 4, '0-4'), (4, 8, '4-8'), (8, 20.1, '8-20'), (8, 12, '8-12'), (12, 20.1, '12-20')]:
            b = g[(g.dom_hz > lo_) & (g.dom_hz <= hi_)]
            bands.append([name, len(b), round(float(b.hit.mean()), 3)] + wil(int(b.hit.sum()), len(b)))
        hf = g[g.dom_hz > 8].set_index('trace_name').hit
        bb = base.reindex(hf.index)
        HFR.append(dict(run=r, lab=lab, kind=kind, seed=seed, thr=float(g.threshold.iloc[0]), recall=round(float(op.recall), 3),
                        fp=round(float(op.pre_fp_per_hr), 1), eq=round(float(op.eq_fp), 3), mae=round(float(op.mae_s), 3), bands=bands,
                        gained=int((hf & ~bb).sum()), lost=int((~hf & bb).sum())))

# Marine 2026-10-07 items 1-5: augmentation loss ablation, batch/lr, time stretch, retrain
TS_ = os.path.expanduser('~/surfcat/data/qc/threshold_sweep')
MD = os.path.expanduser('~/surfcat/models/su_picker')
AQ = os.path.expanduser('~/surfcat/data/qc/aug_loss')
cond = pd.read_csv(f'{AQ}/conditions.csv')
AUGL = {}
for r, g in cond.groupby('run', sort=False):
    c = {a.condition: [round(a.loss, 5), round(a.sem, 5), None if pd.isna(a.share_fired) else round(a.share_fired, 3)] for a in g.itertuples()}
    w = pd.read_csv(f'{AQ}/windows_{r}.csv')
    clean = c['clean'][0]
    bins = [('noise window', w.snr_db.isna())]
    for lo_, hi_, lab in [(-99, 0, '< 0'), (0, 3, '0-3'), (3, 6, '3-6'), (6, 10, '6-10'), (10, 20, '10-20'), (20, 30, '20-30'), (30, 999, '> 30')]:
        bins.append((lab, (w.snr_db > lo_) & (w.snr_db <= hi_)))
    exc = (w.ce - clean).clip(lower=0).sum()
    SB = [[lab, int(m_.sum()), round(float(w.ce[m_].mean()), 5), round(float(w.ce[m_].median()), 5), round(float((w.ce[m_] - clean).clip(lower=0).sum() / exc), 3)] for lab, m_ in bins]
    steps = ['EventStack', 'EqNegative', 'EqOverlay', 'RealNoise', 'BandwidthSim', 'ComponentDropout', 'Gaps', 'PolarityGain']
    FIRED = [[k, round(float(w[k].mean()), 3), round(float(w.ce[w[k]].mean()), 5), round(float(w.ce[~w[k]].mean()), 5)] for k in steps]
    AUGL[r] = dict(c=c, snr=SB, fired=FIRED, n=len(w))

def _log(r):
    f = f'{MD}/{r}/log.csv'
    return pd.read_csv(f) if os.path.exists(f) else None
def _op(r, veto=True):
    f = f'{TS_}/dev_sweep_{r}_veto.csv'
    if not os.path.exists(f):
        return None
    g = pd.read_csv(f); g = g[(g.run == f'{r}_veto0.5') & (g.ckpt == 'best') & (g.pre_fp_per_hr <= 3)]
    if g.empty:
        return None
    a = g.loc[g.recall.idxmax()]
    return [round(a.threshold, 2), round(a.recall, 3), round(a.pre_fp_per_hr, 1), round(a.eq_fp, 3), round(a.mae_s, 3)]
def _jumps(v):
    v = np.asarray(v, float)[10:]
    c = np.abs(np.diff(v)) / v[:-1]
    return [round(float(c.mean()), 3), round(float((c > .1).mean()), 3)] if len(c) > 2 else [None, None]
def _done(r):
    return os.path.exists(f'{MD}/{r}/summary.json')

BATCH = []
for r, lab, bs, lr in [('v4_scratch_eqclass_gaussian', 'batch 64, lr 1e-3', 64, 1e-3), ('v4s_bs128', 'batch 128, lr 1.4e-3', 128, 1.4e-3),
                       ('v4s_bs256', 'batch 256, lr 2e-3', 256, 2e-3), ('v4s_bs256_lr1e3', 'batch 256, lr 1e-3', 256, 1e-3), ('v4s_bs256_lr5e4', 'batch 256, lr 5e-4', 256, 5e-4)]:
    l = _log(r)
    if l is None:
        continue
    best = json.load(open(f'{MD}/{r}/summary.json'))['best_epoch'] if _done(r) else None
    BATCH.append(dict(run=r, lab=lab, bs=bs, lr=lr, noise=round(lr * lr / bs * 1e8, 2), steps=None, done=_done(r), best=best, n=len(l),
                      rows=[[int(a.epoch), round(a.train_loss, 5), round(a.dev_loss, 5)] for a in l.itertuples()],
                      jumps=_jumps(l.dev_loss), op=_op(r) if _done(r) else None, min_dev=round(float(l.dev_loss.min()), 5)))

STR = json.load(open(f'{H}/stretch.json'))
_sw = os.path.expanduser('~/surfcat/data/qc/train_snr/stretch_windows.csv')
if os.path.exists(_sw):   # real training pipeline (seed 0, 3,000 draws): replace the simulated mix
    w_ = pd.read_csv(_sw); w_ = w_[~w_.noise & w_.dom.notna()]
    aft = w_.dom.to_numpy(); bef = np.where(w_.s.notna(), w_.dom * w_.s.fillna(1), w_.dom)
    ed = [0, 2, 4, 6, 8, 12, 20.01]
    STR['mix'] = dict(edges=['0-2', '2-4', '4-6', '6-8', '8-12', '12-20'], n=len(w_),
                      before=[round(float(v), 4) for v in np.histogram(bef, ed)[0] / len(w_)], after=[round(float(v), 4) for v in np.histogram(aft, ed)[0] / len(w_)],
                      stretched=round(float(w_.s.notna().mean()), 3), compressed=round(float((w_.s < 1).mean()), 3),
                      hf_before=round(float((bef > 8).mean()), 3), hf_after=round(float((aft > 8).mean()), 3),
                      vhf_before=round(float((bef > 12).mean()), 3), vhf_after=round(float((aft > 12).mean()), 3), real=True)
RT = []
for r, lab, kind, seed in [('v4_scratch_eqclass_gaussian', 'v4 baseline', 'baseline', 0), ('v4s_s1', 'v4 baseline', 'baseline', 1),
                           ('v4s_tilt', 'spectral tilt', 'tilt', 0), ('v4s_tilt_s1', 'spectral tilt', 'tilt', 1),
                           ('v4s_hfos', 'oversample > 8 Hz', 'hfos', 0), ('v4s_tilt_hfos', 'tilt + oversample', 'both', 0),
                           ('v4s_stretch', 'time stretch', 'stretch', 0), ('v4s_stretch_s1', 'time stretch', 'stretch', 1)]:
    l = _log(r)
    if l is None:
        continue
    done = _done(r)
    best = json.load(open(f'{MD}/{r}/summary.json'))['best_epoch'] if done else None
    b = l[l.epoch == best].iloc[0] if done else l.iloc[-1]
    RT.append(dict(run=r, lab=lab, kind=kind, seed=seed, done=done, best=best, n=len(l), op=_op(r) if done else None,
                   tr=round(float(b.train_loss), 5), dv=round(float(b.dev_loss), 5),
                   rows=[[int(a.epoch), round(a.train_loss, 5), round(a.dev_loss, 5)] for a in l.itertuples()]))
s = open(f'{H}/template.html').read()
for k, val in {'__DATA__': json.dumps(D, separators=(',', ':')), '__MISSGAL__': json.dumps(MISSGAL), '__MISSGALHTML__': '\n'.join(f'    <figure><img src="{f}" alt="{lab} miss example"><figcaption><b>{lab}.</b> {cap}</figcaption></figure>' for f, lab, cap in MISSGAL), '__SWEEP__': json.dumps(SW, separators=(',', ':')),
               '__VETO__': json.dumps(VETO, separators=(',', ':')), '__FREQ__': json.dumps(FREQ), '__GRID30__': json.dumps(g30), '__SEAM__': open(f'{H}/seam.json').read(), '__STITCH__': json.dumps(STITCH), '__EQCAP__': json.dumps(EQCAP, separators=(',', ':')), '__SCR__': json.dumps(SCR, separators=(',', ':')), '__DIAG__': json.dumps(DIAG, separators=(',', ':')), '__TILT__': open(f'{H}/tilt.json').read(), '__AUG3__': json.dumps(AUG3, separators=(',', ':')), '__EMA__': json.dumps(EMA, separators=(',', ':')), '__HFR__': json.dumps(HFR, separators=(',', ':')), '__HFRFIND__': json.dumps(open(f'{H}/hfr_findings.html').read() if os.path.exists(f'{H}/hfr_findings.html') else ''), '__MOVE__': json.dumps(MOVE), '__AUGL__': json.dumps(AUGL, separators=(',', ':')), '__BATCH__': json.dumps(BATCH, separators=(',', ':')), '__STR__': json.dumps(STR, separators=(',', ':')), '__RT__': json.dumps(RT, separators=(',', ':')), '__BATCHFIND__': json.dumps(open(f'{H}/batch_findings.html').read() if os.path.exists(f'{H}/batch_findings.html') else ''), '__BA__': json.dumps(BEFORE_AFTER), '__EQCHK__': open(f'{H}/eqcheck.json').read(), '__XLOC__': open(f'{H}/xloc.json').read(), '__XPROC__': open(f'{H}/xproc.json').read(), '__XRES__': open(f'{H}/xres.json').read(), '__XVER__': open(f'{H}/xver_section.html').read(), '__XDIAG__': open(f'{H}/xdiag_section.html').read(), '__XAMP__': open(f'{H}/xamp_section.html').read(), '__XDRAIN__': open(f'{H}/xdrain_section.html').read(), '__XMAXERR__': open(f'{H}/xmaxerr_section.html').read(), '__XASSOC__': open(f'{H}/xassoc_section.html').read(), '__XNWAC__': open(f'{H}/xnwac_section.html').read(), '__XROBUST__': open(f'{H}/xrobust_section.html').read(), '__XPFIND__': open(f'{H}/xproc_findings.html').read(), '__EQCHKFIND__': json.dumps(open(f'{H}/eqcheck_findings.html').read() if os.path.exists(f'{H}/eqcheck_findings.html') else ''),
               '__T30LO__': f"{t['test (official)'][2]:.2f}", '__T30HI__': f"{t['test (official)'][3]:.2f}",
               '__R2023__': f"{t['test 2023+'][1]:.2f}", '__RHOOD__': f"{t['test Mt Hood <2023'][1]:.2f}",
               '__RNBT__': f"{t['Newberry test (2023+)'][1]:.2f}", '__RNBD__': f"{t['Newberry dev'][1]:.2f}"}.items():
    s = s.replace(k, val)
assert '__' not in s.replace('__proto__', ''), [x for x in s.split() if '__' in x][:5]
open(f'{H}/su_picker_v4.html', 'w').write(inline_imgs(s))
print(len(s))
