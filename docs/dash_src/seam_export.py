import os, sys, json, numpy as np, pandas as pd, torch
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_v4_eval import RUN, CKPT
from surfcat.pick.evaluate import RUNS, SR
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import load_dataset
model = SuSpecPicker.load(os.path.join(RUNS, RUN, CKPT)).cuda().eval()
data = load_dataset(cache='full'); md = data.metadata
i = int(md.index[md.trace_name == 'bucket14$26,:3,:60000'][0]); x, m = data.get_sample(i)
T0, T1, HZ = 160, 205, 20
def win(s):
    w = x[:, s * SR:s * SR + 12000].astype(np.float64); w = (w - w.mean(-1, keepdims=True)) / (w.std(-1, keepdims=True) + 1e-10)
    with torch.no_grad(): p = model(torch.from_numpy(w[None]).float().cuda())[0, 0].cpu().numpy()
    full = np.full(60000, np.nan); full[s * SR:s * SR + 12000] = p
    seg = full[T0 * SR:T1 * SR].reshape(-1, SR // HZ)
    return [None if np.isnan(v) else round(float(v), 3) for v in np.nanmax(np.where(np.isnan(seg), -1, seg), 1)]
z = sosfiltfilt(butter(4, [1, 20], 'bandpass', fs=SR, output='sos'), x[0])[T0 * SR:T1 * SR]
z = z / np.abs(z).max()
lo = z.reshape(-1, 5).min(1); hi = z.reshape(-1, 5).max(1)
out = dict(info=f"{m['station_network_code']}.{m['station_code']} {m['station_channel_code']} · Mt Hood · {m['trace_first_arrival_time'][:16]} UTC · test",
           t0=T0, t1=T1, hz=HZ, pick=180, wave_hz=20, lo=[round(float(v), 3) for v in lo], hi=[round(float(v), 3) for v in hi],
           wins={str(s): win(s) for s in sorted({60, 120, 180, 90, 150} | set(range(60, 201, 20)))})
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'seam.json'), 'w'), separators=(',', ':'))
for s, v in out['wins'].items():
    a = np.array([np.nan if q is None else q for q in v]); k = np.nanargmax(a); print(s, round(np.nanmax(a), 2), 'at', T0 + k / HZ)
