"""Animation examples for dashboard section 1 (ex_su, ex_eq, ex_eq2) -> patched into data.json.

Windows use the scored stitching (evaluate.STRIDE / EDGE), so the curve the page builds
from them equals clip_pe. Each example also carries a 20 Hz zoom of every window's
output around the pick for the zoomed panel.
"""
import os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from scipy.signal import butter, sosfiltfilt
from su_v4_eval import OUT, RUN, CKPT, vet
from su_eq_like import clip_pe
from surfcat.pick.evaluate import RUNS, SR, STRIDE, EDGE, window_starts
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset
from surfcat.pick.eq_bank import load_bank
from surfcat.pick import augment as A
H = os.path.dirname(os.path.abspath(__file__))
R2 = lambda a, k=3: [round(float(x), k) if np.isfinite(x) else None for x in a]
WIN, ZOOM, ZK = 12000, 15, 5                  # 120 s windows; zoom +-15 s at 100/5 = 20 Hz
dev = 'cuda'; model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).to(dev).eval()
sos = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')

def windows(x):
    st = window_starts(x.shape[-1], WIN, STRIDE)
    w = np.stack([x[:, s:s + WIN] for s in st]).astype(np.float64)
    w = (w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-10)
    with torch.no_grad():
        p = model(torch.from_numpy(w).float().to(dev)).cpu().numpy()
        sp = model.spectrogram(torch.from_numpy(w).float().to(dev))[:, 0].cpu().numpy()
    return st, p, sp

def env(y, k):
    y = y[:len(y) // k * k].reshape(-1, k); return R2(y.min(1), 3), R2(y.max(1), 3)

def zoom(z, st, p, pe, pick):
    a = max(0, int(pick - ZOOM * SR)) // ZK * ZK; b = min(len(z), int(pick + ZOOM * SR)) // ZK * ZK
    wins = []
    for i, s in enumerate(st):
        lo, hi = max(a, s), min(b, s + WIN)
        if hi <= lo: continue
        wins.append(dict(s=int(s / SR), i0=(lo - a) // ZK,
                         P=R2(p[i, 0, lo - s:hi - s].reshape(-1, ZK).max(1)), E=R2(p[i, 2, lo - s:hi - s].reshape(-1, ZK).max(1))))
    zz = z[a:b]
    return dict(t0=a / SR, hz=SR // ZK, wave=R2(zz[::2] / np.abs(zz).max(), 3), wave_hz=SR // 2, wins=wins,
                P=R2(pe[0, a:b].reshape(-1, ZK).max(1)), Pv=R2(vet(pe)[a:b].reshape(-1, ZK).max(1)), E=R2(pe[1, a:b].reshape(-1, ZK).max(1)))

def clip(x, pick, kind, info):
    st, p, sp = windows(x)
    z = sosfiltfilt(sos, x[0]); zn = z / np.abs(z).max()
    lo, hi = env(zn, 20)                      # 5 Hz envelope
    pe = clip_pe(model, x, dev)               # scored stitching
    wins = [dict(s=int(s / SR), P=R2(p[i, 0].reshape(-1, 20).max(1), 3), E=R2(p[i, 2].reshape(-1, 20).max(1), 3)) for i, s in enumerate(st)]
    k = int(np.argmin([abs(s + WIN // 2 - pick) for s in st]))
    S = sp[k][:, ::4]; S = (S - S.min()) / (S.max() - S.min())
    return dict(kind=kind, info=info, pick=pick / SR, others=[], lo=lo, hi=hi, wins=wins, edge=EDGE / SR, stride=STRIDE / SR,
                P=R2(pe[0].reshape(-1, 20).max(1)), Pv=R2(vet(pe).reshape(-1, 20).max(1)), E=R2(pe[1].reshape(-1, 20).max(1)),
                spec=dict(start=int(st[k] / SR), f=[1, 20], img=(S * 99).round().astype(int).tolist()),
                zwin=R2(sosfiltfilt(sos, x[0, st[k]:st[k] + WIN])[::10] / np.abs(x[0, st[k]:st[k] + WIN]).max(), 3),
                zoom=zoom(z, st, p, pe, pick))

D = json.load(open(f'{H}/data.json'))
t = pd.read_csv(f'{OUT}/traces.csv').merge(pd.read_csv(f'{OUT}/spectral_features.csv'), on='trace_name', how='left')
data = load_dataset(cache='full'); pos = pd.Series(data.metadata.index, index=data.metadata.trace_name)
cand = t[(t.split == 'test') & t.hit & (t.n_comp == 3) & (t.snr_db.between(18, 28)) & (t.n_picks == 1) & (t.volcano == 'Mt_Rainier')].sort_values('peak', ascending=False)
r = cand.iloc[0]; x, mm = data.get_sample(int(pos[r.trace_name]))
D['ex_su'] = clip(x, float(mm['trace_first_arrival_sample']), 'su', f"{r.station} {r.channel} · {r.volcano.replace('_',' ')} · {r.pick_time[:16]} UTC · SNR {r.snr_db:.0f} dB")
aug = A.load_config(os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
bank = load_bank(os.path.join(REPO, aug['augment']['earthquake']['bank']), cache='full')
for key, i in [('ex_eq', 1174), ('ex_eq2', 518)]:
    xb, mb = bank.get_sample(i)
    D[key] = clip(xb, float(mb['trace_p_arrival_sample']), 'eq', f"{mb['station_network_code']}.{mb['station_code']} · M{mb['source_magnitude']:.1f} {mb['source_type']} · {mb['path_ep_distance_km']:.0f} km from station")
json.dump(D, open(f'{H}/data.json', 'w'), separators=(',', ':'))
for k in ['ex_su', 'ex_eq', 'ex_eq2']:
    e = D[k]; print(k, e['info'], 'windows', len(e['wins']), 'zoom windows', [w['s'] for w in e['zoom']['wins']], 'max P', max(v or 0 for v in e['P']))
