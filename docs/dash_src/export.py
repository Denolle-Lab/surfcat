import os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from scipy.signal import butter, sosfiltfilt
from su_v4_eval import OUT, RUN, CKPT, THR, vet
from su_eq_like import clip_pe
from surfcat.pick.evaluate import RUNS, SR, window_starts
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset
from surfcat.pick.eq_bank import load_bank
from surfcat.pick import augment as A
D = {}
R2 = lambda a, k=3: [round(float(x), k) if np.isfinite(x) else None for x in a]
meta = pd.read_csv(f'{REPO}/data/su_picker_v1/metadata.csv', low_memory=False)
ex = pd.read_csv(f'{REPO}/splits/su_picker_v1_exclude.csv')
meta = meta[~meta.trace_name_original.isin(ex.trace_name_original)]
meta['year'] = meta.trace_first_arrival_time.str[:4].astype(int)
D['years'] = meta.groupby(['year', 'split']).size().unstack(fill_value=0).reset_index().values.tolist()
D['volc'] = meta.groupby(['source_volcano', 'split']).size().unstack(fill_value=0).reset_index().values.tolist()
D['split_tot'] = {s: [int((meta.split == s).sum()), int(meta[meta.split == s].source_id.nunique())] for s in ['train', 'dev', 'test']}
D['ncomp'] = meta.trace_n_components.value_counts().to_dict()
bm = pd.read_csv(f'{REPO}/data/eq_bank/eq_bank_v1/metadata.csv')
D['bank'] = dict(n=len(bm), split=bm.split.value_counts().to_dict(),
                 dist=np.histogram(bm.path_ep_distance_km, [0, 25, 50, 100, 200, 400, 2000])[0].tolist(),
                 mag=np.histogram(bm.source_magnitude.dropna(), [-1, 0, 1, 2, 3, 4, 9])[0].tolist(),
                 types=bm.source_type.value_counts().to_dict())
logs = {}
for r in ['v1_gaussian', 'v1_triangle', 'v2_eq_gaussian', 'v2_eq_triangle', 'v3_ft_eqpeak01_gaussian', 'v3_ft_eqpeak03_gaussian', 'v4_eqclass_gaussian']:
    l = pd.read_csv(f'{RUNS}/{r}/log.csv'); s = json.load(open(f'{RUNS}/{r}/summary.json'))
    logs[r] = dict(best=s['best_epoch'], rows=[[int(a.epoch), round(a.f1, 4), round(a.recall, 4), round(a.dev_loss, 5), None if 'eq_fp' not in l or pd.isna(a.eq_fp) else round(a.eq_fp, 4)] for a in l.itertuples()])
D['logs'] = logs
D['summary'] = pd.read_csv(f'{OUT}/summary.csv').round(4).replace({np.nan: None}).to_dict('records')
t = pd.read_csv(f'{OUT}/traces.csv'); m = pd.read_csv(f'{OUT}/misses.csv'); f = pd.read_csv(f'{OUT}/spectral_features.csv')
t = t.merge(m[['trace_name', 'miss_type', 'offset_s']], on='trace_name', how='left').merge(f, on='trace_name', how='left')
t['miss_type'] = t.miss_type.fillna('hit')
bins = lambda c, e: [[f'{e[i]}–{e[i+1]}', int(((t[c] > e[i]) & (t[c] <= e[i+1])).sum()), round(float(t[(t[c] > e[i]) & (t[c] <= e[i+1])].hit.mean()), 3)] for i in range(len(e) - 1)]
D['snr_bins'] = bins('snr_db', [-50, 3, 6, 10, 15, 20, 30, 80])
D['dist_bins'] = bins('dist_km', [0, 2, 5, 10, 20, 50])
te = t[t.split == 'test']
D['volc_test'] = [[v, int(len(g)), round(g.hit.mean(), 3)] for v, g in te.groupby('volcano')]
D['volc_dev'] = [[v, int(len(g)), round(g.hit.mean(), 3)] for v, g in t[t.split == 'dev'].groupby('volcano')]
D['miss_types'] = pd.crosstab(m.miss_type, m.split).reset_index().values.tolist()
st = t.groupby(['station', 'channel']).agg(n=('hit', 'size'), miss=('hit', lambda x: int((~x).sum())), recall=('hit', 'mean'), snr=('snr_db', 'median'), d=('dist_km', 'first'), volc=('volcano', 'first')).reset_index()
D['stations'] = st.sort_values('miss', ascending=False).head(15).round(2).replace({np.nan: None}).values.tolist()
D['msh_test_sta'] = te[te.volcano == 'Mt_St_Helens'].groupby(['station', 'channel']).hit.agg(['size', 'mean']).reset_index().query('size>=8').round(3).values.tolist()
cols = ['snr_db', 'snr_1_20_db', 'snr_gt20_db', 'snr_lt1_db', 'f_peak_hz', 'frac_gt20', 'frac_lt1', 'dist_km', 'quality']
grp = t.groupby('miss_type')
D['spec_cmp'] = {k: {c: round(float(g[c].median()), 3) if g[c].notna().any() else None for c in cols} | {'n': int(len(g)), 'n3c': round(float((g.n_comp == 3).mean()), 3)} for k, g in grp}
D['scatter'] = [[round(r.snr_db, 1) if np.isfinite(r.snr_db) else None, round(r.peak, 3), r.miss_type, r.split, r.station, r.volcano, None if pd.isna(r.dist_km) else round(r.dist_km, 1)] for r in t.itertuples()]
# animation examples
dev = 'cuda'; model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to(dev).eval()
data = load_dataset(cache='full'); md = data.metadata; pos = pd.Series(md.index, index=md.trace_name)
sos = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')
def windows(x):
    n = x.shape[-1]; st = window_starts(n, 12000, 6000)
    w = np.stack([x[:, s:s + 12000] for s in st]).astype(np.float64)
    w = (w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-10)
    with torch.no_grad():
        p = model(torch.from_numpy(w).float().to(dev)).cpu().numpy()
        sp = model.spectrogram(torch.from_numpy(w).float().to(dev))[:, 0].cpu().numpy()
    return st, p, sp
def env(y, k):
    y = y[:len(y) // k * k].reshape(-1, k); return R2(y.min(1), 3), R2(y.max(1), 3)
def clip(x, pick, others, kind, info):
    st, p, sp = windows(x)
    z = sosfiltfilt(sos, x[0]); z = z / np.abs(z).max()
    lo, hi = env(z, 20)                       # 5 Hz envelope
    pe = clip_pe(model, x, dev)
    wins = [dict(s=int(s / SR), P=R2(p[i, 0].reshape(-1, 20).max(1), 3), E=R2(p[i, 2].reshape(-1, 20).max(1), 3)) for i, s in enumerate(st)]
    k = int(np.argmin([abs(s + 6000 - pick) for s in st]))
    S = sp[k][:, ::4]; S = (S - S.min()) / (S.max() - S.min()); 
    return dict(kind=kind, info=info, pick=pick / SR, others=[o / SR for o in others], lo=lo, hi=hi, wins=wins,
                P=R2(pe[0].reshape(-1, 20).max(1)), Pv=R2(vet(pe).reshape(-1, 20).max(1)), E=R2(pe[1].reshape(-1, 20).max(1)),
                spec=dict(start=int(st[k] / SR), f=[1, 20], img=(S * 99).round().astype(int).tolist()),
                zwin=R2(sosfiltfilt(sos, x[0, st[k]:st[k] + 12000])[::10] / np.abs(x[0, st[k]:st[k] + 12000]).max(), 3))
cand = t[(t.split == 'test') & t.hit & (t.n_comp == 3) & (t.snr_db.between(18, 28)) & (t.n_picks == 1) & (t.volcano == 'Mt_Rainier')].sort_values('peak', ascending=False)
r = cand.iloc[0]; x, mm = data.get_sample(int(pos[r.trace_name]))
D['ex_su'] = clip(x, float(mm['trace_first_arrival_sample']), [], 'su', f"{r.station} {r.channel} · {r.volcano.replace('_',' ')} · {r.pick_time[:16]} UTC · SNR {r.snr_db:.0f} dB")
aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
for key, i in [('ex_eq', 1174), ('ex_eq2', 518)]:
    xb, mb = bank.get_sample(i); pp = float(mb['trace_p_arrival_sample'])
    D[key] = clip(xb, pp, [], 'eq', f"{mb['station_network_code']}.{mb['station_code']} · M{mb['source_magnitude']:.1f} {mb['source_type']} · {mb['path_ep_distance_km']:.0f} km from station")
json.dump(D, open(os.path.join(os.path.dirname(__file__), 'data.json'), 'w'), separators=(',', ':'))
print('ok', os.path.getsize(os.path.join(os.path.dirname(__file__), 'data.json')), 'ex_eq' in D)
