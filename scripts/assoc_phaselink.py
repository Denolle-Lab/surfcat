"""PhaseLink (Ross et al. 2019) on the continuous v4 / v3 picks (section 27), P only.

PhaseLink links picks with a recurrent network: for each pick (the root), the next picks within
T_WIN s are fed in time order as (x, y, t - t_root, phase, valid) and a stacked bidirectional GRU
gives each the probability that it belongs to the root's event; links above a threshold are
clustered into events. The network (StackedGRU) and the clustering (link_phases) follow
~/tools/PhaseLink (github.com/interseismic/PhaseLink, MIT licence, Z. Ross); the training set is
synthetic and built for these networks instead of from a 1D travel-time table:

  data   samples of T_WIN s on the station geometry of a random group (km from its volcano's
         summit, 85% of stations up): 0-2 surface events (60% within 4 km of the summit, the
         rest 4-20 km), apparent speed 1.5-3.5 km/s, pick error N(0, 0.3-1.2 s) clipped at
         2.5 s, detection probability 0.95 exp(-d / D) with D 5-30 km, a second late pick at
         20% of picking stations, and noise picks at 1-15 per station-hour (the continuous
         v4 / v3 picks run 1.4-12.7 / 0.6-8.8 per station-hour, ~90% never associated).
         Root = first pick; label 1 = same event as the root (a noise root links to nothing).
  train  BCE with logits on the valid positions, AdamW, 5% held out.
  run    every group, model and config (link threshold x minimum stations n): link, cluster
         (nucleate with >= n links, merge clusters sharing >= n - 1 picks), one pick per
         station (the earliest), locate with the section 19 locator (esec_locate.robust, as
         the window associator) for origin time and location; keep if >= n consistent picks
         (|residual| <= 3 s); events within 10 s of a kept one with more picks are dropped.

Run in the seisbench-310 env (torch, GPU):
    ~/miniconda3/envs/seisbench-310/bin/python scripts/assoc_phaselink.py data|train|run
Out: data/assoc/phaselink/{train.npz, model.pt, train_log.csv},
     data/assoc/out/phaselink/<model>/p<thr>_n<n>/<group>.csv (columns as assoc_run.py)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esec_locate as L  # noqa: E402

A = os.path.join(L.REPO, 'data', 'assoc')
PL = os.path.join(A, 'phaselink')
VOLC = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959),
        'baker': (48.7768, -121.8144)}
T_WIN, N_MAX, BOX = 60.0, 64, 50.0          # s, picks per sequence, km half-width for x / y scaling
N_SAMPLES = 300_000
CFGS = [dict(thr=t, n=n) for t in (0.5, 0.7, 0.9) for n in (4, 5)]
cfg_name = lambda c: f'p{c["thr"]}_n{c["n"]}'


def frames():
    """Per group: (station table with x, y, z km from the frame origin, (lat0, lon0)). Origin = the
    volcano summit, or the station mean for groups away from the volcanoes."""
    G = pd.read_csv(os.path.join(A, 'groups.csv'))
    sta = pd.read_csv(os.path.join(A, 'stations.csv'))
    sta['id'] = sta.net + '.' + sta.sta
    out = {}
    for g in G.itertuples():
        s = sta[sta.id.isin(g.stations.split())].drop_duplicates('id').reset_index(drop=True)
        lat0, lon0 = VOLC.get(g.volc, (s.lat.mean(), s.lon.mean()))
        x, y = L.km_xy(s.lat.values, s.lon.values, lat0, lon0)
        out[g.group] = (s.assign(x=x, y=y, z=s.elev_m.values / 1000), (lat0, lon0))
    return out


# --------------------------------------------------------------------------------------- data
def sample(rng, geo):
    xs, ys, zs = geo[rng.integers(len(geo))]
    up = rng.random(len(xs)) < 0.85
    if up.sum() < 4:
        up[:] = True
    xs, ys, zs = xs[up], ys[up], zs[up]
    P = []                                                    # (x, y, t, event id; 0 = noise)
    u = rng.random()
    for e in range(0 if u < 0.15 else 1 if u < 0.85 else 2):
        t0 = 0.0 if (e == 0 and rng.random() < 0.6) else rng.uniform(0, T_WIN)
        r = 4 * np.sqrt(rng.random()) if rng.random() < 0.6 else np.sqrt(rng.uniform(16, 400))
        az = rng.uniform(0, 2 * np.pi)
        ex, ey, ez = r * np.sin(az), r * np.cos(az), max(0.8, 3.0 - 0.12 * r)
        v, sig, D = rng.uniform(1.5, 3.5), rng.uniform(0.3, 1.2), rng.uniform(5, 30)
        d = np.sqrt((xs - ex) ** 2 + (ys - ey) ** 2 + (zs - ez) ** 2)
        tt = t0 + d / v + np.clip(rng.normal(0, sig, len(d)), -2.5, 2.5)
        for k in np.where(rng.random(len(d)) < 0.95 * np.exp(-d / D))[0]:
            P.append((xs[k], ys[k], tt[k], e + 1))
            if rng.random() < 0.2:
                P.append((xs[k], ys[k], tt[k] + rng.uniform(3, 30), 0))
    rate = np.exp(rng.uniform(np.log(1), np.log(15))) / 3600
    for _ in range(rng.poisson(rate * 1.5 * T_WIN * len(xs))):
        k = rng.integers(len(xs))
        P.append((xs[k], ys[k], rng.uniform(-0.5 * T_WIN, T_WIN), 0))
    X = np.zeros((N_MAX, 5), np.float32)
    Y = np.zeros(N_MAX, np.float32)
    if not P:
        return X, Y
    P = np.array(sorted(P, key=lambda p: p[2]))
    P[:, 2] -= P[0, 2]
    P = P[P[:, 2] <= T_WIN][:N_MAX]
    n = len(P)
    X[:n, 0] = (P[:, 0] + BOX) / (2 * BOX)
    X[:n, 1] = (P[:, 1] + BOX) / (2 * BOX)
    X[:n, 2] = P[:, 2] / T_WIN
    X[:n, 4] = 1.0
    root = P[0, 3]
    Y[:n] = (P[:, 3] == root) if root > 0 else 0
    Y[0] = 1.0
    return X, Y


def data(args):
    os.makedirs(PL, exist_ok=True)
    F = frames()
    geo = [(s.x.values, s.y.values, s.z.values) for s, _ in F.values() if len(s) >= 4]
    rng = np.random.default_rng(0)
    X = np.zeros((N_SAMPLES, N_MAX, 5), np.float32)
    Y = np.zeros((N_SAMPLES, N_MAX), np.float32)
    t = time.time()
    for i in range(N_SAMPLES):
        X[i], Y[i] = sample(rng, geo)
    np.savez_compressed(os.path.join(PL, 'train.npz'), X=X, Y=Y)
    root_ev = (Y[:, 1:].sum(1) > 0).mean()
    print(f'{N_SAMPLES} samples in {time.time() - t:.0f} s; root linked to other picks in {root_ev:.0%}; '
          f'picks per sample {X[:, :, 4].sum(1).mean():.1f}', flush=True)


# -------------------------------------------------------------------------------------- model
def model_cls():
    import torch

    class StackedGRU(torch.nn.Module):          # as phaselink_train.StackedGRU
        def __init__(self):
            super().__init__()
            self.hidden_size = 128
            self.fc = torch.nn.ModuleList([torch.nn.Linear(5, 32)] + [torch.nn.Linear(32, 32) for _ in range(4)])
            self.fc6 = torch.nn.Linear(2 * self.hidden_size, 1)
            self.gru1 = torch.nn.GRU(32, self.hidden_size, batch_first=True, bidirectional=True)
            self.gru2 = torch.nn.GRU(self.hidden_size * 2, self.hidden_size, batch_first=True, bidirectional=True)

        def forward(self, x):
            for f in self.fc:
                x = torch.nn.functional.relu(f(x))
            x = self.gru1(x)[0]
            x = self.gru2(x)[0]
            return self.fc6(x).squeeze(-1)

    return StackedGRU


def train(args):
    import torch
    z = np.load(os.path.join(PL, 'train.npz'))
    X, Y = torch.from_numpy(z['X']), torch.from_numpy(z['Y'])
    n_val = len(X) // 20
    dev = 'cuda'
    net = model_cls()().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    Xv, Yv = X[:n_val].to(dev), Y[:n_val].to(dev)
    Xt, Yt = X[n_val:].to(dev), Y[n_val:].to(dev)
    log, best = [], np.inf
    for ep in range(20):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        tot = 0.0
        for k in range(0, len(Xt), 512):
            b = perm[k:k + 512]
            m = Xt[b, :, 4]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]), Yt[b], reduction='none') * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        net.eval()
        with torch.no_grad():
            pr = torch.cat([torch.sigmoid(net(Xv[k:k + 2048])) for k in range(0, len(Xv), 2048)])
            m = Xv[:, :, 4] > 0
            m[:, 0] = False                                      # the root is always 1
            yv, pv = Yv[m] > 0.5, pr[m] > 0.5
            vloss = torch.nn.functional.binary_cross_entropy(pr[m].clamp(1e-6, 1 - 1e-6), Yv[m]).item()
            prec = (yv & pv).sum().item() / max(pv.sum().item(), 1)
            rec = (yv & pv).sum().item() / max(yv.sum().item(), 1)
        log.append(dict(epoch=ep, train_loss=tot / len(Xt), val_loss=vloss, val_precision=prec, val_recall=rec))
        print(log[-1], flush=True)
        if vloss < best:
            best = vloss
            torch.save(net.state_dict(), os.path.join(PL, 'model.pt'))
    pd.DataFrame(log).to_csv(os.path.join(PL, 'train_log.csv'), index=False)


# ---------------------------------------------------------------------------------------- run
def link_phases(Y, n_min_nucl, n_min_merge):
    """phaselink_eval.link_phases: Y[i, j] = pick i + j linked to root pick i."""
    clusters = []
    for i in range(Y.shape[0]):
        idx = np.where(Y[i])[0]
        if idx.size < n_min_nucl:
            continue
        s = set((idx + i).tolist())
        if clusters:
            common = [len(c & s) for c in clusters]
            j = int(np.argmax(common))
            if common[j] >= n_min_merge:
                clusters[j] |= s
                continue
        clusters.append(s)
    return clusters


def link_probs(net, p, dev):
    """(n_picks, N_MAX) link probability of each following pick to each root pick."""
    import torch
    n = len(p)
    X = np.zeros((n, N_MAX, 5), np.float32)
    t = p.t.values
    for i in range(n):
        j = np.arange(i, min(i + N_MAX, n))
        j = j[t[j] - t[i] <= T_WIN]
        X[i, :len(j), 0] = (p.x.values[j] + BOX) / (2 * BOX)
        X[i, :len(j), 1] = (p.y.values[j] + BOX) / (2 * BOX)
        X[i, :len(j), 2] = (t[j] - t[i]) / T_WIN
        X[i, :len(j), 4] = 1.0
    out = np.zeros((n, N_MAX), np.float32)
    with torch.no_grad():
        for k in range(0, n, 4096):
            out[k:k + 4096] = torch.sigmoid(net(torch.from_numpy(X[k:k + 4096]).to(dev))).cpu().numpy()
    out[X[:, :, 4] == 0] = 0.0
    return out


def events(p, prob, frame, c):
    lat0, lon0 = frame
    rows = []
    for cl in link_phases(prob >= c['thr'], c['n'], c['n'] - 1):
        q = p.loc[sorted(cl)].sort_values('t').drop_duplicates('id')
        if len(q) < c['n']:
            continue
        cx, cy = q.x.head(4).median(), q.y.head(4).median()
        q = q[np.hypot(q.x - cx, q.y - cy) <= L.MAX_DIST]
        if len(q) < c['n']:
            continue
        ax = np.arange(-25, 25.01, 0.5)
        gx, gy = [a.ravel() for a in np.meshgrid(cx + ax, cy + ax)]
        gz = L.elevation(lat0 + gy / 110.57, lon0 + gx / (111.32 * np.cos(np.radians(lat0)))) / 1000
        b, st = L.robust(q.assign(sta=q.id)[['sta', 'x', 'y', 'z', 't']], (gx, gy, gz), L.VELS)
        if len(st) < c['n'] or np.abs(st.res).max() > L.MAX_RES:
            continue
        rows.append(dict(_t=b['t0'], time=pd.Timestamp(b['t0'], unit='s', tz='UTC').isoformat(),
                         lat=lat0 + b['y'] / 110.57, lon=lon0 + b['x'] / (111.32 * np.cos(np.radians(lat0))),
                         depth_km=-b['z'], n_picks=len(st),
                         picks=' '.join(f'{s}@{pd.Timestamp(tt, unit="s", tz="UTC").isoformat()}' for s, tt in zip(st.sta, st.t))))
    rows.sort(key=lambda r: -r['n_picks'])
    kept = []
    for r in rows:                                               # one event per 10 s, most picks wins
        if all(abs(r['_t'] - k['_t']) > 10 for k in kept):
            kept.append(r)
    kept.sort(key=lambda r: r['_t'])
    return pd.DataFrame(kept, columns=['_t', 'time', 'lat', 'lon', 'depth_km', 'n_picks', 'picks']).drop(columns='_t')


def run(args):
    import torch
    dev = 'cuda'
    net = model_cls()().to(dev)
    net.load_state_dict(torch.load(os.path.join(PL, 'model.pt'), map_location=dev))
    net.eval()
    F = frames()
    timing = []
    for g, (s, frame) in F.items():
        pf = os.path.join(A, 'picks', f'{g}.csv')
        if not os.path.exists(pf):
            continue
        P = pd.read_csv(pf)
        for model in ('a4', 'a3'):
            p = P[P.model == model].copy()
            p['id'] = p.net + '.' + p.sta
            p = p.merge(s[['id', 'x', 'y', 'z']], on='id')
            p['t'] = pd.to_datetime(p.time.str.replace('Z', ''), utc=True).astype('int64') / 1e9
            p = p.sort_values('t').reset_index(drop=True)
            t0 = time.time()
            prob = link_probs(net, p, dev) if len(p) else np.zeros((0, N_MAX))
            for c in CFGS:
                d = os.path.join(A, 'out', 'phaselink', model, cfg_name(c))
                os.makedirs(d, exist_ok=True)
                E = events(p, prob, frame, c) if len(p) >= c['n'] else pd.DataFrame(columns=['time', 'lat', 'lon', 'depth_km', 'n_picks', 'picks'])
                E.to_csv(os.path.join(d, f'{g}.csv'), index=False)
            timing.append(dict(group=g, model=model, picks=len(p), seconds=time.time() - t0))
            print(g, model, len(p), 'picks', f'{time.time() - t0:.1f} s', flush=True)
    pd.DataFrame(timing).to_csv(os.path.join(PL, 'run_timing.csv'), index=False)


if __name__ == '__main__':
    {'data': data, 'train': train, 'run': run}[sys.argv[1]](None)
