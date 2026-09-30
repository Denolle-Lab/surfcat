"""Training-time augmentation for the su first-arrival picker.

Every augmentation runs on the fly, so the stored dataset (training_set.py)
stays one clean 600 s clip per station-pick.  Each class is a SeisBench
augmentation: a callable on the generator's state_dict, so a pipeline drops
into seisbench.generate.GenericGenerator unchanged.

Order matters and is fixed by build_pipeline():

    arrivals -> event stacking -> window -> real noise -> bandwidth
    -> component dropout -> gaps -> polarity/gain -> normalise -> label

Stacking happens on the full clip so the stacked onset can land anywhere;
noise and bandwidth act on the cropped window; the label is built last from
the arrival samples every step keeps up to date in metadata['_arrivals'].

Validation and test get the same window and label steps with no
augmentation, and a window position fixed per trace so the validation loss
is comparable between epochs.  Final test evaluation slides over the whole
clip instead (evaluate.py).

Probabilities and ranges live in config/su_picker_augment.yaml.  Every step
writes its name to metadata['_augs'] when it fires, which is what
scripts/su_augment_gallery.py counts.
"""
import os
import zlib

import numpy as np
import pandas as pd
import seisbench.generate as sbg
import yaml
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 100.0
ARR = '_arrivals'
AUGS = '_augs'


def _other_arrivals(value):
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == '':
        return []
    return [int(v) for v in str(value).split(';')]


def _mark(metadata, name):
    metadata[AUGS] = metadata.get(AUGS, ()) + (name,)


def _trace_seed(metadata):
    return zlib.crc32(str(metadata.get('trace_name', '')).encode())


class CollectArrivals:
    """Put the first arrival and any other su arrivals in the clip into one array."""

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        arr = [int(metadata['trace_first_arrival_sample'])]
        arr += _other_arrivals(metadata.get('trace_other_arrival_samples'))
        metadata[ARR] = np.array(sorted(arr), dtype=float)
        metadata[AUGS] = ()


class EventStack:
    """Overlay a second train clip so its onset lands later than the first.

    Both onsets are labelled: the picker runs on sliding windows of continuous
    data, where each event's first arrival at the station is a target.
    Synthetic, so kept rare.  Donors come from clean_donors(): a donor's
    pre-onset past lands inside the window, so any event there would be
    presented unlabelled.
    """

    def __init__(self, dataset, train_idx, p=0.1, delay_s=(5.0, 90.0),
                 amp_ratio=(0.3, 3.0), rng=None):
        self.dataset, self.train_idx, self.p = dataset, np.asarray(train_idx), p
        self.delay_s, self.amp_ratio = delay_s, amp_ratio
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        if self.rng.random() >= self.p:
            return
        x, metadata = state_dict['X']
        j = int(self.rng.choice(self.train_idx))
        y, ymeta = self.dataset.get_sample(j)
        first = int(metadata['trace_first_arrival_sample'])
        shift = int(self.rng.uniform(*self.delay_s) * SR)
        # y's onset is at its own first-arrival sample; move it to first + shift
        offset = first + shift - int(ymeta['trace_first_arrival_sample'])
        y = np.roll(y, offset, axis=-1)
        if offset > 0:
            y[:, :offset] = 0
        else:
            y[:, offset:] = 0
        y = y * (self._rms(x, first) / max(self._rms(y, first + shift), 1e-12)
                 * self.rng.uniform(*self.amp_ratio))
        y[x.std(axis=-1) == 0] = 0                    # keep missing components missing
        state_dict['X'] = (x + y.astype(x.dtype), metadata)
        # the donor's own later su picks move with it and stay labelled
        yarr = offset + np.array([int(ymeta['trace_first_arrival_sample'])]
                                 + _other_arrivals(ymeta.get('trace_other_arrival_samples')))
        yarr = yarr[(yarr >= 0) & (yarr < x.shape[-1])]
        metadata[ARR] = np.sort(np.append(metadata[ARR], yarr))
        _mark(metadata, 'stack')

    @staticmethod
    def _rms(x, onset, n=int(5 * SR)):
        seg = x[0, onset:onset + n]
        return float(np.sqrt(np.mean(seg.astype(float) ** 2))) if seg.size else 0.0


class OnsetWindow:
    """Crop a window with the first arrival at a uniformly random position.

    With probability p_noise the window is instead taken from the pre-pick
    part of the clip, ending at least noise_gap_s before the earliest
    arrival, and carries no onset.  deterministic=True fixes the draw per
    trace (validation).
    """

    def __init__(self, windowlen=12000, margin=200, p_noise=0.1, noise_gap_s=10.0,
                 deterministic=False, rng=None):
        self.windowlen, self.margin, self.p_noise = windowlen, margin, p_noise
        self.noise_gap = int(noise_gap_s * SR)
        self.deterministic = deterministic
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        rng = (np.random.default_rng(_trace_seed(metadata)) if self.deterministic
               else self.rng)
        first = int(metadata['trace_first_arrival_sample'])
        n = x.shape[-1]
        latest_noise_start = int(metadata[ARR].min()) - self.noise_gap - self.windowlen
        if rng.random() < self.p_noise and latest_noise_start >= 0:
            start = int(rng.integers(0, latest_noise_start + 1))
            _mark(metadata, 'noise_window')
        else:
            lo = max(first - self.windowlen + self.margin, 0)
            hi = min(first - self.margin, n - self.windowlen)
            start = int(rng.integers(lo, hi + 1))
        state_dict['X'] = (x[:, start:start + self.windowlen].copy(), metadata)
        metadata[ARR] = metadata[ARR] - start
        metadata['_window_start'] = start


class RealNoise:
    """Add real pre-pick noise from the same station at a target SNR.

    Noise comes from another train clip at the same station when one exists,
    otherwise from this clip's own pre-pick noise (same station, same day).
    It only ever lowers the SNR: when the drawn target is above the window's
    current SNR nothing is added.  SNR is signal power over noise power in
    2-10 Hz on Z: the excess power in the 5 s after the onset over the 20 s
    before it, so a negative target in dB is reachable.
    """

    def __init__(self, dataset, noise_bank, p=0.3, snr_db=(-5.0, 20.0),
                 noise_gap_s=10.0, rng=None):
        self.dataset, self.bank, self.p, self.snr_db = dataset, noise_bank, p, snr_db
        self.noise_gap = int(noise_gap_s * SR)
        self.rng = rng or np.random.default_rng()
        self.sos = butter(4, [2, 10], 'bandpass', fs=SR, output='sos')

    def snr_db_of(self, z, onset):
        f = sosfiltfilt(self.sos, z.astype(float))
        sig = f[onset:onset + int(5 * SR)]
        noi = f[max(onset - int(20 * SR), 0):max(onset - 10, 0)]
        if sig.size < 50 or noi.size < 50:
            return None
        excess = sig.var() - noi.var()
        if excess <= 0 or noi.var() == 0:
            return None
        return 10 * np.log10(excess / noi.var())

    def _noise(self, metadata, length):
        key = (metadata['station_network_code'], metadata['station_code'])
        others = [i for i in self.bank.get(key, ()) if i != metadata.get('_index')]
        if others:
            y, ymeta = self.dataset.get_sample(int(self.rng.choice(others)))
            earliest = min([int(ymeta['trace_first_arrival_sample'])]
                           + _other_arrivals(ymeta.get('trace_other_arrival_samples')))
        else:
            y, earliest = self._clip, int(metadata['_clip_earliest'])
        stop = earliest - self.noise_gap - length
        if stop < 0:
            return None
        s = int(self.rng.integers(0, stop + 1))
        return y[:, s:s + length].astype(float)

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        if self.rng.random() >= self.p:
            return
        onsets = metadata[ARR][(metadata[ARR] >= 0) & (metadata[ARR] < x.shape[-1])]
        if onsets.size == 0:
            return
        onset = int(onsets.min())
        current = self.snr_db_of(x[0], onset)
        target = self.rng.uniform(*self.snr_db)
        if current is None or target >= current:
            return
        noise = self._noise(metadata, x.shape[-1])
        if noise is None or noise[0].std() == 0:
            return
        f = sosfiltfilt(self.sos, x[0].astype(float))
        old = f[max(onset - int(20 * SR), 0):onset - 10].var()
        signal = old * 10 ** (current / 10)
        nf = sosfiltfilt(self.sos, noise[0]).var()
        # add noise power so that signal / (old + added) hits the target
        scale = np.sqrt(max(signal / 10 ** (target / 10) - old, 0.0) / max(nf, 1e-24))
        noise[x.std(axis=-1) == 0] = 0
        state_dict['X'] = ((x + scale * noise).astype(x.dtype), metadata)
        metadata['_snr_db_target'] = target
        _mark(metadata, 'real_noise')


class KeepClip:
    """Hold the full clip for RealNoise's own-clip fallback, before windowing."""

    def __init__(self, real_noise):
        self.real_noise = real_noise

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        self.real_noise._clip = x
        metadata['_clip_earliest'] = int(metadata[ARR].min())


class BandwidthSim:
    """Downsample a native-100 Hz window to 50 or 40 Hz and back up.

    Mimics the 50 Hz (31% of clips) and 40 Hz instruments on modern data.
    Traces already recorded below 100 Hz are left alone.
    """

    def __init__(self, p=0.2, rates=(50, 40), rng=None):
        self.p, self.rates = p, rates
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        if (self.rng.random() >= self.p
                or float(metadata.get('trace_sampling_rate_native_hz', SR)) < SR):
            return
        low = int(self.rng.choice(self.rates))
        g = np.gcd(int(SR), low)
        down = resample_poly(x.astype(float), low // g, int(SR) // g, axis=-1)
        up = resample_poly(down, int(SR) // g, low // g, axis=-1)[:, :x.shape[-1]]
        if up.shape[-1] < x.shape[-1]:
            up = np.pad(up, ((0, 0), (0, x.shape[-1] - up.shape[-1])))
        state_dict['X'] = (up.astype(x.dtype), metadata)
        _mark(metadata, f'bandwidth_{low}')


class ComponentDropout:
    """Zero the horizontals of a multi-component window (vertical-only stations)."""

    def __init__(self, p=0.3, rng=None):
        self.p = p
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        if self.rng.random() >= self.p or not np.any(x[1:]):
            return
        x[1:] = 0
        _mark(metadata, 'component_dropout')


class Gaps:
    """Zero one or two short segments, never within keep_s of an onset."""

    def __init__(self, p=0.05, length_s=(0.5, 10.0), keep_s=2.0, rng=None):
        self.p, self.length_s, self.keep = p, length_s, int(keep_s * SR)
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        if self.rng.random() >= self.p:
            return
        n = x.shape[-1]
        for _ in range(int(self.rng.integers(1, 3))):
            length = int(self.rng.uniform(*self.length_s) * SR)
            start = int(self.rng.integers(0, max(n - length, 1)))
            if any(start - self.keep < a < start + length + self.keep
                   for a in metadata[ARR]):
                continue
            x[:, start:start + length] = 0
            _mark(metadata, 'gap')


class PolarityGain:
    """Random sign and gain.  The label carries neither, so both are free."""

    def __init__(self, p_flip=0.5, gain_db=(-20.0, 20.0), rng=None):
        self.p_flip, self.gain_db = p_flip, gain_db
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        g = 10 ** (self.rng.uniform(*self.gain_db) / 20)
        if self.rng.random() < self.p_flip:
            g = -g
            _mark(metadata, 'polarity_flip')
        state_dict['X'] = ((x * g).astype(x.dtype), metadata)


class FirstArrivalLabeller:
    """Two output channels: first arrival (Gaussian per onset) and noise = 1 - it.

    sigma_s is wider than PhaseNet's 0.1 s: the analyst picks are stored to
    the whole second, and su onsets are emergent.
    """

    def __init__(self, sigma_s=0.5, key=('X', 'y')):
        self.sigma = sigma_s * SR
        self.key = key

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]
        t = np.arange(x.shape[-1])
        p = np.zeros(x.shape[-1])
        for a in metadata[ARR]:
            if -4 * self.sigma < a < x.shape[-1] + 4 * self.sigma:
                p = np.maximum(p, np.exp(-0.5 * ((t - a) / self.sigma) ** 2))
        state_dict[self.key[1]] = (np.stack([p, 1 - p]).astype(np.float32), metadata)


class TagIndex:
    """Record the dataset index so RealNoise never picks the trace itself."""

    def __init__(self, dataset):
        self.names = {n: i for i, n in enumerate(dataset.metadata.trace_name)}

    def __call__(self, state_dict):
        _, metadata = state_dict['X']
        metadata['_index'] = self.names.get(metadata.get('trace_name'))


_BP_1_20 = butter(4, [1, 20], 'bandpass', fs=SR, output='sos')


def donor_features(dataset, idx, pre_s=(118, 2), post_s=30):
    """Pre-onset burst measures of each trace, for screening event_stack donors.

    On the 1-20 Hz Z trace, a 2 s RMS envelope sampled every 1 s.  `burst` is
    the envelope's peak over its median in the pre-onset span (pre_s[0] to
    pre_s[1] s before the pick, which is where a stacked donor's past lands in
    a 120 s window); `rel_amp` is that peak over the envelope peak in the
    post_s s after the pick.  A donor with a big burst before its own pick
    carries an event the stack would present as unlabelled.
    """
    rows = []
    n = int(2 * SR)
    for i in idx:
        x, m = dataset.get_sample(int(i))
        key = m.get('trace_name', str(i))
        on = int(m['trace_first_arrival_sample'])
        f = sosfiltfilt(_BP_1_20, x[0].astype(float))
        env = np.sqrt(np.convolve(f ** 2, np.ones(n) / n, 'same'))
        pre = env[max(on - int(pre_s[0] * SR), 0):on - int(pre_s[1] * SR):int(SR)]
        post = env[on - int(SR):on + int(post_s * SR):int(SR)]
        med = float(np.median(pre)) if pre.size else 0.0
        peak = float(pre.max()) if pre.size else 0.0
        top = float(post.max()) if post.size else 0.0
        rows.append((int(i), key, peak / med if med > 0 else np.inf,
                     peak / top if top > 0 else np.inf))
    return pd.DataFrame(rows, columns=['index', 'trace_name', 'burst', 'rel_amp'])


def clean_donors(dataset, idx, burst=3.0, rel_amp=0.2, cache=None):
    """Train indices safe to stack: no pre-onset burst >= burst x median that is
    also >= rel_amp of the onset peak.  Flat or empty traces are dropped too.
    Features are cached by trace_name, so the cache survives a filtered
    dataset (thresholds are applied after, so they can change)."""
    idx = np.asarray(idx)
    names = dataset.metadata.trace_name.to_numpy()[idx]
    f = None
    if cache and os.path.exists(cache):
        f = pd.read_csv(cache).set_index('trace_name')
        if not set(names) <= set(f.index):
            f = None
    if f is None:
        f = donor_features(dataset, idx).set_index('trace_name')
        if cache:
            f.to_csv(cache)
    f = f.loc[names].assign(index=idx).set_index('index')
    bad = ((f.burst >= burst) & (f.rel_amp >= rel_amp)) | ~np.isfinite(f.burst) \
        | ~np.isfinite(f.rel_amp)
    return f.index[~bad].to_numpy()


def noise_bank(metadata):
    """Train traces per (network, station).  Only train: val/test never leak in."""
    train = metadata[metadata.split == 'train']
    return {k: g.index.to_list()
            for k, g in train.groupby(['station_network_code', 'station_code'])}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline(dataset, split, cfg, seed=None):
    """Augmentation list for a GenericGenerator over `dataset` (full, unsplit)."""
    rng = np.random.default_rng(seed)
    w, lab = cfg['window'], cfg['label']
    window_len = int(w['length_s'] * SR)
    tail = [sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type='std'),
            FirstArrivalLabeller(sigma_s=lab['sigma_s']),
            sbg.ChangeDtype(np.float32)]
    if split != 'train':
        return [CollectArrivals(),
                OnsetWindow(window_len, int(w['margin_s'] * SR), p_noise=w['p_noise'],
                            noise_gap_s=w['noise_gap_s'], deterministic=True)] + tail

    a = cfg['augment']
    meta = dataset.metadata
    train_idx = meta.index[meta.split == 'train'].to_numpy()
    scr = a['event_stack'].get('donor_screen', {})
    cache = scr.get('cache')
    if cache and not os.path.isabs(cache):
        cache = os.path.join(str(dataset.path), cache)
    donors = clean_donors(dataset, train_idx, scr.get('burst', 3.0),
                          scr.get('rel_amp', 0.2), cache)
    noise = RealNoise(dataset, noise_bank(meta), p=a['real_noise']['p'],
                      snr_db=tuple(a['real_noise']['snr_db']),
                      noise_gap_s=w['noise_gap_s'], rng=rng)
    return [
        TagIndex(dataset),
        CollectArrivals(),
        EventStack(dataset, donors, p=a['event_stack']['p'],
                   delay_s=tuple(a['event_stack']['delay_s']),
                   amp_ratio=tuple(a['event_stack']['amp_ratio']), rng=rng),
        KeepClip(noise),
        OnsetWindow(window_len, int(w['margin_s'] * SR), p_noise=w['p_noise'],
                    noise_gap_s=w['noise_gap_s'], rng=rng),
        noise,
        BandwidthSim(p=a['bandwidth']['p'], rates=tuple(a['bandwidth']['rates_hz']), rng=rng),
        ComponentDropout(p=a['component_dropout']['p'], rng=rng),
        Gaps(p=a['gaps']['p'], length_s=tuple(a['gaps']['length_s']), rng=rng),
        PolarityGain(p_flip=a['polarity_gain']['p_flip'],
                     gain_db=tuple(a['polarity_gain']['gain_db']), rng=rng),
    ] + tail
