"""Train SuSpecPicker from scratch on the su picker dataset (train split only).

Train windows go through the full augmentation pipeline (augment.py); dev
windows get the fixed-per-trace window and no augmentation, so the dev loss
compares between epochs.  The test split is never read here.

Each epoch logs train loss, dev loss and dev pick metrics with one pick per
window (the P maximum, if it passes the threshold):
  recall     share of onset windows whose pick is within tolerance of an onset
  precision  share of picks within tolerance of an onset (noise-window picks
             count as false)
  mae_s      mean |pick - onset| over the hits

With train.eq_peak_weight > 0 the loss adds weight x eq_peak_loss (the
highest first-arrival probability on earthquake samples, model.py), and the
model is selected on dev loss + weight x the same term over the earthquake
bank's dev windows, so the selected model is the one best at both.

The best model by that score (by dev loss when the weight is 0) is saved in
SeisBench format (model.save), so SuSpecPicker.load(<run>/best) gives a model
ready for annotate().

Usage:  python -m surfcat.pick.train --run v1_baseline [--epochs 1 --limit 256]
"""
import argparse
import copy
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from surfcat.pick import augment as A
from surfcat.pick.model import SuSpecPicker, eq_peak_loss, first_arrival_loss
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.training_set import REPO, load_dataset

RUNS = os.path.join(REPO, 'models', 'su_picker')


class Windows(Dataset):
    """One pipeline pass per item over `idx` (positions in the full dataset)."""

    def __init__(self, data, idx, pipeline, guard_s=3.0):
        self.data, self.idx, self.pipeline = data, np.asarray(idx), pipeline
        self.guard_s = guard_s

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        state = {'X': self.data.get_sample(int(self.idx[i]))}
        for step in self.pipeline:
            step(state)
        x, m = state['X']
        on = m[A.ARR][(m[A.ARR] >= 0) & (m[A.ARR] < x.shape[-1])]
        return (x, state['y'][0], np.float32(on.min() if on.size else -1),
                A.eq_penalty_mask(m, x.shape[-1], self.guard_s))


def reseed_worker(_):
    """Forked workers inherit one copy of the pipeline's Generator: reseed it
    per worker (and per epoch), or every worker draws the same augmentations."""
    info = torch.utils.data.get_worker_info()
    seed = info.seed % 2 ** 32
    seen = set()
    for step in info.dataset.pipeline:
        rng = getattr(step, 'rng', None)
        if isinstance(rng, np.random.Generator) and id(rng) not in seen:
            rng.bit_generator.state = np.random.PCG64(seed + len(seen)).state
            seen.add(id(rng))


def pick_metrics(p, onset, threshold, tol):
    """p (N, samples) first-arrival probability, onset (N,) sample or -1."""
    peak, at = p.max(1), p.argmax(1)
    picked = peak >= threshold
    has = onset >= 0
    hit = picked & has & (np.abs(at - onset) <= tol)
    recall, precision = hit.sum() / max(has.sum(), 1), hit.sum() / max(picked.sum(), 1)
    return dict(recall=recall, precision=precision,
                f1=2 * recall * precision / max(recall + precision, 1e-9),
                mae_s=float(np.abs(at - onset)[hit].mean() / 100) if hit.any() else np.nan,
                noise_fp=(picked & ~has).sum() / max((~has).sum(), 1))


@torch.no_grad()
def ema_update(ema, model, decay):
    """Exponential moving average of the weights and of the float buffers
    (BatchNorm running stats). Copying the raw model's running stats instead
    leaves them out of step with the averaged weights, which wrecked the EMA
    model's dev loss (0.06 vs 0.022 raw, recall 0)."""
    for e, m in zip(ema.parameters(), model.parameters()):
        e.lerp_(m, 1.0 - decay)
    for e, m in zip(ema.buffers(), model.buffers()):
        if e.is_floating_point():
            e.lerp_(m, 1.0 - decay)
        else:
            e.copy_(m)


def run_epoch(model, loader, device, opt=None, eq_weight=0.0, ema=None, ema_decay=0.999, clip=None):
    """Mean cross-entropy and mean eq peak loss per window; dev also returns
    the P probabilities and onsets."""
    model.train(opt is not None)
    ce_sum, eq_sum, eq_n, probs, onsets, e_max = 0.0, 0.0, 0, [], [], []
    with torch.set_grad_enabled(opt is not None):
        for x, y, onset, mask in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            logits = model(x, logits=True)
            ce = first_arrival_loss(logits, y)
            eq = eq_peak_loss(logits, mask)
            n_eq = int(mask.any(1).sum())
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                (ce + eq_weight * eq).backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                if ema is not None:
                    ema_update(ema, model, ema_decay)
            else:
                sm = torch.softmax(logits, 1)
                probs.append(sm[:, 0].cpu().numpy())
                onsets.append(onset.numpy())
                if sm.shape[1] > 2:
                    e_max.append(sm[:, 2].amax(1).cpu().numpy())
            ce_sum += ce.item() * len(x)
            eq_sum += eq.item() * n_eq
            eq_n += n_eq
    ce_mean, eq_mean = ce_sum / len(loader.dataset), eq_sum / max(eq_n, 1)
    run_epoch.e_max = np.concatenate(e_max) if e_max else None
    if opt is not None:
        return ce_mean, eq_mean, None, None
    return ce_mean, eq_mean, np.concatenate(probs), np.concatenate(onsets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--model-config', default=os.path.join(REPO, 'config', 'su_picker_model.yaml'))
    ap.add_argument('--augment-config', default=os.path.join(REPO, 'config', 'su_picker_augment.yaml'))
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--limit', type=int, help='cap train/dev traces (smoke tests)')
    ap.add_argument('--no-preload', action='store_true')
    ap.add_argument('--label-shape', choices=A.FirstArrivalLabeller.SHAPES,
                    help='override label.shape in the augment config')
    ap.add_argument('--eq-peak-weight', type=float,
                    help='override train.eq_peak_weight in the model config')
    ap.add_argument('--eq-peak-warmup', type=int,
                    help='epochs over which the eq peak weight ramps up linearly from 0')
    ap.add_argument('--lr', type=float, help='override train.lr')
    ap.add_argument('--batch-size', type=int, help='override train.batch_size')
    ap.add_argument('--workers', type=int, help='override train.workers (data-loader processes)')
    ap.add_argument('--dropout', type=float, help='override model.dropout')
    ap.add_argument('--seed', type=int, help='override train.seed (weights init, sampling, augmentation)')
    ap.add_argument('--ema', type=float, help='keep an EMA of the weights with this decay per step; '
                                              'dev scoring, selection and saved models use the EMA weights')
    ap.add_argument('--warmup-epochs', type=int, help='linear lr warmup from 0.1x over this many epochs')
    ap.add_argument('--clip-grad', type=float, help='clip the gradient norm to this value')
    ap.add_argument('--hf-oversample', type=float,
                    help='draw train traces whose onset dominant frequency is above --hf-min-hz this many '
                         'times as often (data/qc/train_snr/traces.csv, scripts/su_train_snr.py)')
    ap.add_argument('--hf-min-hz', type=float, default=8.0)
    ap.add_argument('--eq-class', action='store_true',
                    help='third output channel for earthquake P onsets (label.eq_class); '
                         'with --init, grows a 2-class model to 3 classes')
    ap.add_argument('--init', help='start from these weights, e.g. v2_eq_gaussian/best '
                                   '(relative to models/su_picker); architecture from that model')
    ap.add_argument('--volcanoes', help='comma list of source_volcano values: train and dev, and the '
                                        'donor / real-noise pools, use only these (e.g. Mt_Rainier)')
    ap.add_argument('--balance-volcano', action='store_true',
                    help='draw train traces so each volcano with >= --balance-min train traces gets an equal '
                         'share; smaller ones keep their natural share')
    ap.add_argument('--balance-min', type=int, default=100)
    ap.add_argument('--dev-augment', action='store_true',
                    help='dev windows get the train augmentation, fixed per trace, from held-out sources '
                         '(Marine 2026-10-12: train and dev share one distribution)')
    args = ap.parse_args()

    cfg, aug = A.load_config(args.model_config), A.load_config(args.augment_config)
    tr, ev = cfg['train'], cfg['eval']
    epochs = args.epochs or tr['epochs']
    overrides = {k: v for k, v in [('eq_peak_weight', args.eq_peak_weight),
                                   ('eq_peak_warmup', args.eq_peak_warmup),
                                   ('lr', args.lr), ('init', args.init),
                                   ('seed', args.seed), ('batch_size', args.batch_size),
                                   ('workers', args.workers), ('ema', args.ema),
                                   ('warmup_epochs', args.warmup_epochs),
                                   ('clip_grad', args.clip_grad),
                                   ('hf_oversample', args.hf_oversample),
                                   ('volcanoes', args.volcanoes),
                                   ('balance_volcano', args.balance_volcano or None),
                                   ('dev_augment', args.dev_augment or None)] if v is not None}
    if args.balance_volcano:
        overrides['balance_min'] = args.balance_min
    if args.hf_oversample:
        overrides['hf_min_hz'] = args.hf_min_hz
    tr.update(overrides)
    eq_w, warmup = float(tr.get('eq_peak_weight', 0.0)), int(tr.get('eq_peak_warmup', 0))
    out = os.path.join(RUNS, args.run)
    os.makedirs(out, exist_ok=True)
    shutil.copy(args.model_config, out)
    shutil.copy(args.augment_config, out)
    if args.dropout is not None:
        cfg['model']['dropout'] = args.dropout
        overrides['dropout'] = args.dropout
    if args.eq_class:
        aug['label']['eq_class'] = True
        cfg['model']['n_classes'] = 3
    if args.label_shape:
        aug['label']['shape'] = args.label_shape
    if args.label_shape or args.eq_class:
        with open(os.path.join(out, 'label_override.yaml'), 'w') as f:
            yaml.safe_dump({'label': aug['label']}, f)
    if overrides:
        with open(os.path.join(out, 'train_override.yaml'), 'w') as f:
            yaml.safe_dump({'train': overrides}, f)
    print('label', aug['label'], 'train overrides', overrides)

    torch.manual_seed(tr['seed'])
    rng = np.random.default_rng(tr['seed'])
    data = load_dataset(cache=None if args.no_preload else 'full')
    if not args.no_preload:
        t = time.time()
        data.preload_waveforms()
        print(f'preloaded {len(data)} traces in {time.time() - t:.0f} s')
    meta = data.metadata
    keep = meta.source_volcano.isin(tr['volcanoes'].split(',')) if tr.get('volcanoes') else True
    idx = {s: meta.index[(meta.split == s) & keep].to_numpy() for s in ('train', 'dev')}
    if args.limit:
        idx = {s: np.sort(rng.choice(v, min(args.limit, len(v)), replace=False))
               for s, v in idx.items()}
    print({s: len(v) for s, v in idx.items()})

    eq_cfg = aug.get('augment', {}).get('earthquake', {})
    guard_s = eq_cfg.get('guard_s', 3.0)
    bank = None
    if eq_cfg.get('p_negative', 0) or eq_cfg.get('p_overlay', 0):
        path = eq_cfg['bank'] if os.path.isabs(eq_cfg['bank']) else os.path.join(REPO, eq_cfg['bank'])
        bank = load_bank(path, cache=None if args.no_preload else 'full')
        if not args.no_preload:
            bank.preload_waveforms()
        print(f'earthquake bank: {len(bank)} clips', bank.metadata.split.value_counts().to_dict())

    loaders = {}
    for s in ('train', 'dev'):
        pool = idx[s] if tr.get('volcanoes') else None
        ds = Windows(data, idx[s], A.build_pipeline(data, s, aug, seed=tr['seed'], eq_bank=bank,
                                                    augment_eval=bool(tr.get('dev_augment')), pool=pool),
                     guard_s)
        sampler = None
        if s == 'train' and tr.get('balance_volcano'):
            vol = meta.source_volcano.to_numpy()[idx[s]]
            names, counts = np.unique(vol, return_counts=True)
            big = counts >= tr['balance_min']
            small_share = counts[~big].sum() / counts.sum()
            share = {n: (1 - small_share) / big.sum() if b else c / counts.sum()
                     for n, c, b in zip(names, counts, big)}
            wts = np.array([share[v] / dict(zip(names, counts))[v] for v in vol])
            print('volcano balance:', {n: f'{c} traces -> {share[n]:.1%}' for n, c in zip(names, counts)})
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.as_tensor(wts, dtype=torch.double), len(wts), replacement=True,
                generator=torch.Generator().manual_seed(tr['seed']))
        if s == 'train' and tr.get('hf_oversample'):
            dom = pd.read_csv(os.path.join(REPO, 'data', 'qc', 'train_snr', 'traces.csv'),
                              usecols=['trace_name', 'dom_hz']).set_index('trace_name').dom_hz
            hf = meta.trace_name.iloc[idx[s]].map(dom).fillna(0).to_numpy() > tr['hf_min_hz']
            wts = np.where(hf, float(tr['hf_oversample']), 1.0)
            print(f'hf oversample: {hf.sum()} of {len(hf)} train traces above {tr["hf_min_hz"]} Hz, '
                  f'x{tr["hf_oversample"]} -> {wts[hf].sum() / wts.sum():.0%} of draws')
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.as_tensor(wts, dtype=torch.double), len(wts), replacement=True,
                generator=torch.Generator().manual_seed(tr['seed']))
        loaders[s] = DataLoader(ds, batch_size=tr['batch_size'], shuffle=s == 'train' and sampler is None,
                                sampler=sampler, num_workers=tr['workers'], worker_init_fn=reseed_worker,
                                pin_memory=True, drop_last=s == 'train')

    if bank is not None:
        eq_idx = bank.metadata.index[bank.metadata.split == 'dev'].to_numpy()
        if args.limit:
            eq_idx = eq_idx[:args.limit]
        loaders['dev_eq'] = DataLoader(Windows(bank, eq_idx, A.build_eq_eval_pipeline(aug), guard_s),
                                       batch_size=tr['batch_size'], num_workers=tr['workers'],
                                       pin_memory=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if tr.get('init'):
        init = tr['init'] if os.path.isabs(tr['init']) else os.path.join(RUNS, tr['init'])
        model = SuSpecPicker.load(init).to(device)
        print('initialised from', init)
        if aug['label'].get('eq_class'):
            model.add_eq_class()
    else:
        model = SuSpecPicker(**cfg['model']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr['lr'], weight_decay=tr['weight_decay'])
    wu = int(tr.get('warmup_epochs', 0))
    if wu:
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=wu),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs - wu)], milestones=[wu])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ema_decay = tr.get('ema')
    ema = copy.deepcopy(model).eval() if ema_decay else None
    for q in (ema.parameters() if ema is not None else []):
        q.requires_grad_(False)
    scored = ema if ema is not None else model   # the model dev scores, selection and saves use
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params on {device}')

    if eq_w and 'dev_eq' not in loaders:
        raise SystemExit('eq_peak_weight > 0 needs the earthquake bank (augment.earthquake p > 0)')
    log, best, best_f1, stale = [], np.inf, -1.0, 0
    for epoch in range(1, epochs + 1):
        t = time.time()
        # the selection score below always uses the full weight, so epochs compare
        w_now = eq_w * min(epoch / warmup, 1.0) if warmup else eq_w
        train_loss, train_eq, _, _ = run_epoch(model, loaders['train'], device, opt, w_now,
                                               ema, ema_decay or 0.0, tr.get('clip_grad'))
        dev_loss, _, p, onset = run_epoch(scored, loaders['dev'], device)
        if ema is not None:   # raw weights too, to compare the EMA curve with the plain one
            dev_loss_raw = run_epoch(model, loaders['dev'], device)[0]
        sched.step()
        row = dict(epoch=epoch, eq_weight=w_now, train_loss=train_loss, train_eq_loss=train_eq,
                   dev_loss=dev_loss, **({'dev_loss_raw': dev_loss_raw} if ema is not None else {}),
                   lr=opt.param_groups[0]['lr'], seconds=time.time() - t,
                   **pick_metrics(p, onset, ev['threshold'], ev['tolerance_s'] * 100))
        if 'dev_eq' in loaders:
            _, dev_eq, peq, _ = run_epoch(scored, loaders['dev_eq'], device)
            row['eq_fp'] = float((peq.max(1) >= ev['threshold']).mean())
            if run_epoch.e_max is not None:
                # share of dev earthquake windows the E channel flags (>= 0.5)
                row['eq_detect'] = float((run_epoch.e_max >= 0.5).mean())
            row['dev_eq_loss'] = dev_eq
        row['score'] = dev_loss + eq_w * row.get('dev_eq_loss', 0.0)
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out, 'log.csv'), index=False)
        print(' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}'
                       for k, v in row.items()), flush=True)
        # dev loss is not comparable across label shapes, so also keep the best-F1 model
        if row['f1'] > best_f1:
            best_f1 = row['f1']
            scored.save(os.path.join(out, 'best_f1'))
        if row['score'] < best:
            best, stale = row['score'], 0
            scored.save(os.path.join(out, 'best'))
        else:
            stale += 1
            if stale >= tr['patience']:
                print(f'no dev score improvement in {stale} epochs; stopping')
                break
    scored.save(os.path.join(out, 'last'))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        df = pd.DataFrame(log)
        json.dump(dict(best_score=best, eq_peak_weight=eq_w, epochs_run=epoch,
                       best_epoch=int(df.score.idxmin()) + 1,
                       best_f1=best_f1, best_f1_epoch=int(df.f1.idxmax()) + 1), f, indent=1)


if __name__ == '__main__':
    main()
