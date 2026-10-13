"""Training-time augmentation for the su first-arrival picker.

Every augmentation runs on the fly, so the stored dataset (training_set.py)
stays one clean 600 s clip per station-pick.  Each class is a SeisBench
augmentation: a callable on the generator's state_dict, so a pipeline drops
into seisbench.generate.GenericGenerator unchanged.

Order matters and is fixed by build_pipeline():

    arrivals -> event stacking -> window -> earthquake (negative / overlay)
    -> real noise -> bandwidth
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

    The shifted donor starts (or ends) mid-clip.  A hard edge there is a step
    in the noise level, which shows up as a broadband stripe in the
    spectrogram that the picker could take for an onset, so the donor is
    faded in and out over taper_s with a half-Hann ramp.
    """

    def __init__(self, dataset, train_idx, p=0.1, delay_s=(5.0, 90.0),
                 amp_ratio=(0.3, 3.0), taper_s=5.0, rng=None):
        self.dataset, self.train_idx, self.p = dataset, np.asarray(train_idx), p
        self.delay_s, self.amp_ratio = delay_s, amp_ratio
        self.taper = int(taper_s * SR)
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
        self._fade(y, max(offset, 0), y.shape[-1] + min(offset, 0))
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

    def _fade(self, y, a, b):
        """Half-Hann ramps on the donor's edges at samples a and b (in place)."""
        n = min(self.taper, (b - a) // 2)
        if n < 1:
            return
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
        if a > 0:
            y[:, a:a + n] *= ramp
        if b < y.shape[-1]:
            y[:, b - n:b] *= ramp[::-1]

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


def eq_slice(y, k, windowlen, p_sample):
    """Window of an earthquake-bank clip with the predicted P at window sample k.

    The bank clip has p_sample of data before P and the rest after, so k is
    limited to [p_sample + windowlen - len(clip), p_sample]: a k below 0 puts
    the P before the window (S or coda only)."""
    start = p_sample - k
    return y[:, start:start + windowlen].astype(float)


def eq_k_range(n_clip, windowlen, p_sample, min_k_s=-30.0):
    return max(int(min_k_s * SR), p_sample + windowlen - n_clip), p_sample


def eq_bank_by_station(metadata, split='train'):
    m = metadata[metadata.split == split]
    return {k: g.index.to_numpy()
            for k, g in m.groupby(['station_network_code', 'station_code'])}


class EqWindow:
    """Crop an earthquake-bank sample to a window with no su onset.

    For evaluating on the bank itself (dev eq_fp): the P position is drawn
    from eq_k_range, fixed per trace when deterministic."""

    def __init__(self, windowlen=12000, deterministic=True, rng=None):
        self.windowlen, self.deterministic = windowlen, deterministic
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        y, metadata = state_dict['X']
        rng = (np.random.default_rng(_trace_seed(metadata)) if self.deterministic
               else self.rng)
        p = int(metadata['trace_p_arrival_sample'])
        k = int(rng.integers(*np.add(eq_k_range(y.shape[-1], self.windowlen, p), (0, 1))))
        state_dict['X'] = (eq_slice(y, k, self.windowlen, p).astype(y.dtype), metadata)
        metadata[ARR] = np.array([], dtype=float)
        metadata[AUGS] = ('eq_window',)
        metadata['_eq_k'] = k


class _EqSource:
    """Draw an earthquake window from the bank, same station when possible."""

    def __init__(self, bank, by_station, rng):
        self.bank, self.by_station, self.rng = bank, by_station, rng
        self.all = np.concatenate(list(by_station.values())) if by_station else np.array([])

    def draw(self, metadata, windowlen):
        key = (metadata['station_network_code'], metadata['station_code'])
        pool = self.by_station.get(key)
        if pool is None or not len(pool):
            pool = self.all
        y, ymeta = self.bank.get_sample(int(self.rng.choice(pool)))
        p = int(ymeta['trace_p_arrival_sample'])
        return y, ymeta, p


class EqNegative:
    """Swap the window for an earthquake window with no su onset (label all zero).

    Teaches the picker that an earthquake P or S is not an su first arrival.
    Runs after OnsetWindow; the earthquake's P lands anywhere from 30 s before
    the window to 90 s into it, so P-only, P+S and S/coda-only windows all
    occur."""

    def __init__(self, bank, by_station, p=0.1, rng=None):
        self.p = p
        self.rng = rng or np.random.default_rng()
        self.src = _EqSource(bank, by_station, self.rng)

    def __call__(self, state_dict):
        if self.rng.random() >= self.p or not len(self.src.all):
            return
        x, metadata = state_dict['X']
        y, ymeta, p = self.src.draw(metadata, x.shape[-1])
        k = int(self.rng.integers(*np.add(eq_k_range(y.shape[-1], x.shape[-1], p), (0, 1))))
        state_dict['X'] = (eq_slice(y, k, x.shape[-1], p).astype(x.dtype), metadata)
        metadata[ARR] = np.array([], dtype=float)
        metadata['trace_sampling_rate_native_hz'] = ymeta.get('trace_sampling_rate_native_hz', SR)
        metadata['_eq_k'] = k
        _mark(metadata, 'eq_negative')


class EqOverlay:
    """Add an earthquake to a window that has an su onset; only the su onset is labelled.

    The earthquake P lands anywhere from 30 s before the window to 90 s into
    it, but never within guard_s of an su onset (the label there would be
    ambiguous).  Amplitude: Z RMS of the 10 s after the earthquake P is
    amp_ratio x the Z RMS of the 5 s after the su onset (log-uniform), so the
    earthquake is sometimes much bigger than the su event.  Components missing
    in the su window stay missing.

    max_noise_ratio caps the scale so the earthquake clip's own pre-P noise
    (1-20 Hz Z RMS) is at most that multiple of the su window's noise; 1.0
    raises the noise floor by at most 3 dB.  Without it, noisy bank clips
    scaled up bury the labelled su onset (scripts/su_eq_overlay_noise.py).
    None leaves the scale uncapped (v2-v4 behaviour)."""

    def __init__(self, bank, by_station, p=0.2, amp_ratio=(0.3, 3.0), guard_s=3.0,
                 rng=None, tries=5, max_noise_ratio=None):
        self.p, self.amp_ratio, self.guard = p, amp_ratio, int(guard_s * SR)
        self.max_noise_ratio = max_noise_ratio
        self.rng = rng or np.random.default_rng()
        self.src, self.tries = _EqSource(bank, by_station, self.rng), tries

    @staticmethod
    def _rms(z, a, n):
        seg = z[max(a, 0):max(a + n, 0)]
        return float(np.sqrt(np.mean(seg.astype(float) ** 2))) if seg.size else 0.0

    def __call__(self, state_dict):
        if self.rng.random() >= self.p or not len(self.src.all):
            return
        x, metadata = state_dict['X']
        n = x.shape[-1]
        onsets = metadata[ARR][(metadata[ARR] >= 0) & (metadata[ARR] < n)]
        if onsets.size == 0:
            return
        y, ymeta, p = self.src.draw(metadata, n)
        lo, hi = eq_k_range(y.shape[-1], n, p)
        for _ in range(self.tries):
            k = int(self.rng.integers(lo, hi + 1))
            if np.all(np.abs(onsets - k) > self.guard):
                break
        else:
            return
        e = eq_slice(y, k, n, p)
        e_amp = self._rms(e[0], k, int(10 * SR)) if k >= 0 else self._rms(e[0], 0, int(10 * SR))
        su_amp = self._rms(x[0], int(onsets.min()), int(5 * SR))
        if e_amp == 0 or su_amp == 0:
            return
        ratio = np.exp(self.rng.uniform(*np.log(self.amp_ratio)))
        scale = su_amp / e_amp * ratio
        if self.max_noise_ratio is not None:
            eq_noise = band_rms(y[0, max(p - int(60 * SR), 0):p - int(2 * SR)])
            su_noise = noise_floor(x[0], int(onsets.min()))
            if eq_noise > 0 and su_noise > 0 and scale * eq_noise > self.max_noise_ratio * su_noise:
                scale = self.max_noise_ratio * su_noise / eq_noise
                metadata['_eq_capped'] = True
        e *= scale
        e[x.std(axis=-1) == 0] = 0
        state_dict['X'] = ((x + e).astype(x.dtype), metadata)
        metadata['_eq_k'], metadata['_eq_ratio'], metadata['_eq_scale'] = k, ratio, scale
        _mark(metadata, 'eq_overlay')


_BAND = butter(4, [1.0, 20.0], 'bandpass', fs=SR, output='sos')


def band_rms(z):
    """RMS of z in 1-20 Hz, the model's band (0 for a segment too short to filter)."""
    z = np.asarray(z, dtype=float)
    if z.size < 100:
        return 0.0
    return float(np.sqrt(np.mean(sosfiltfilt(_BAND, z - z.mean()) ** 2)))


def noise_floor(z, onset, pre_s=30.0, gap_s=3.0, min_s=5.0):
    """1-20 Hz noise RMS before an onset: pre_s to gap_s before it, or, when
    the window holds less than min_s of that, the 10th percentile of 2 s block
    RMS over the whole window."""
    a, b = max(onset - int(pre_s * SR), 0), onset - int(gap_s * SR)
    if b - a >= int(min_s * SR):
        return band_rms(z[a:b])
    f = sosfiltfilt(_BAND, np.asarray(z, dtype=float) - np.mean(z))
    blk = int(2 * SR)
    r = np.sqrt((f[:f.size // blk * blk].reshape(-1, blk) ** 2).mean(1))
    return float(np.percentile(r, 10)) if r.size else 0.0


def eq_penalty_mask(metadata, n, guard_s=3.0, pre_s=2.0):
    """(n,) bool: samples where any first-arrival probability is a false pick
    on an earthquake (train.py's eq peak loss).

    Earthquake-only windows (eq_negative, eq_window): the whole window.
    eq_overlay: from pre_s before the earthquake P (window start if the P is
    before it) to the window end, minus guard_s around every labelled su
    arrival.  Any other window: all False."""
    mask = np.zeros(n, dtype=bool)
    augs = metadata.get(AUGS, ())
    if 'eq_negative' in augs or 'eq_window' in augs:
        mask[:] = True
    elif 'eq_overlay' in augs:
        mask[max(int(metadata['_eq_k'] - pre_s * SR), 0):] = True
        g = int(guard_s * SR)
        for a in metadata.get(ARR, ()):
            mask[max(int(a) - g, 0):max(int(a) + g + 1, 0)] = False
    return mask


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


class SpectralTilt:
    """Make the su signal richer in high frequencies, leaving the noise before it alone.

    Small and close su events have higher dominant frequencies, and the picker
    misses them (dev+test recall 0.43 for 12-20 Hz vs 0.91 at 2-4 Hz; only 10%
    of train traces are above 8 Hz). The window is filtered with gain
    (f / pivot)^alpha (flat below fmin and above fmax), rescaled so the 1-20 Hz
    RMS of the 10 s after the onset is unchanged, and blended in from
    ramp_s before the first onset (half-Hann) so the pre-onset noise is kept.
    Unlike BandwidthSim (low-pass), this raises the frequency content.
    Applied before the earthquake and noise steps, so those stay untouched.
    """

    def __init__(self, p=0.3, alpha=(0.5, 1.5), pivot_hz=4.0, fmin=1.0, fmax=20.0, ramp_s=1.0, rng=None):
        self.p, self.alpha, self.pivot = p, alpha, pivot_hz
        self.fmin, self.fmax, self.ramp = fmin, fmax, int(ramp_s * SR)
        self.rng = rng or np.random.default_rng()

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        arr = np.asarray(metadata.get(ARR, []))
        on = arr[(arr >= 0) & (arr < x.shape[-1])]
        if self.rng.random() >= self.p or not on.size:
            return
        k, n = int(on.min()), x.shape[-1]
        alpha = self.rng.uniform(*self.alpha)
        f = np.fft.rfftfreq(n, 1 / SR)
        gain = (np.clip(f, self.fmin, self.fmax) / self.pivot) ** alpha
        y = np.fft.irfft(np.fft.rfft(x.astype(float), axis=-1) * gain, n=n, axis=-1)
        # blend weight: the share of power that is signal, from a 1 s RMS envelope of the
        # 1-20 Hz Z over the pre-onset noise level, so coda that has decayed into the noise
        # (and the noise itself) is not tilted; that would put a noise-level step at the onset
        z = sosfiltfilt(_BAND, x[0].astype(float) - x[0].mean())
        env = np.sqrt(np.convolve(z ** 2, np.ones(int(SR)) / SR, mode='same'))
        nz = noise_floor(x[0], k)
        if not (nz and nz > 0):
            return
        w = np.clip(1 - (nz / np.maximum(env, 1e-12)) ** 2, 0, 1)
        ramp = np.zeros(n)
        a = max(k - self.ramp, 0)
        ramp[a:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k - a) / max(k - a, 1))
        ramp[k:] = 1.0
        w *= ramp
        seg = slice(k, min(k + int(10 * SR), n))
        ref, new = band_rms(x[0, seg]), band_rms((x + w * (y - x))[0, seg])
        if not (ref > 0 and new > 0):
            return
        # rescale the tilted part so the post-onset 1-20 Hz RMS is unchanged
        lo, hi, g = 0.1, 10.0, 1.0
        for _ in range(30):
            g = np.sqrt(lo * hi)
            r = band_rms((x + w * (g * y - x))[0, seg])
            lo, hi = (g, hi) if r < ref else (lo, g)
        state_dict['X'] = ((x + w * (g * y - x)).astype(x.dtype), metadata)
        metadata['_tilt_alpha'] = alpha
        _mark(metadata, 'tilt')


class TimeStretch:
    """Stretch or compress the whole clip in time: duration x s, frequencies / s.

    The physical alternative to SpectralTilt (Marine, 2026-10-07): smaller,
    shorter mass-movement events have higher frequencies, so a compressed
    event (s < 1) stands in for a shorter one rather than for the same event
    with a reshaped spectrum. s is drawn log-uniform from `factor`, then
    raised if needed so the onset's dominant frequency / s stays at or below
    max_hz. Arrivals (and trace_first_arrival_sample) move with the samples.

    Stretching also stretches the pre-onset noise, so only clips whose onset
    SNR (1-20 Hz Z, 10 s after over 3-30 s before) is at least min_snr_db are
    used, and StretchNoise then adds real, unstretched noise on top. Runs on
    the full clip, before OnsetWindow, so a compressed clip still fills a window.
    The label width is not scaled: it encodes pick uncertainty, not the event.
    """

    def __init__(self, p=0.3, factor=(0.5, 1.5), max_hz=20.0, min_snr_db=20.0, rng=None):
        self.p, self.factor, self.max_hz, self.min_snr = p, factor, max_hz, min_snr_db
        self.rng = rng or np.random.default_rng()

    @staticmethod
    def onset_stats(z, k):
        """(SNR dB, dominant Hz) of the 10 s after sample k, or (None, None)."""
        seg = z[k:k + int(10 * SR)]
        nz = noise_floor(z, k)
        if seg.size < 5 * SR or not nz or nz <= 0:
            return None, None
        snr = 20 * np.log10(max(band_rms(seg), 1e-30) / nz)
        spec = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(seg.size)))
        f = np.fft.rfftfreq(seg.size, 1 / SR)
        band = (f >= 1) & (f <= 20)
        return snr, float(f[band][np.argmax(spec[band])])

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        if self.rng.random() >= self.p:
            return
        k = int(metadata[ARR].min())
        if k < 0 or k >= x.shape[-1] or not np.any(x[0]):
            return
        snr, dom = self.onset_stats(x[0].astype(float), k)
        if snr is None or snr < self.min_snr:
            return
        lo, hi = self.factor
        lo = max(lo, dom / self.max_hz)
        if lo > hi:
            return
        s = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        up = int(round(100 * s))
        g = np.gcd(up, 100)
        y = resample_poly(x.astype(float), up // g, 100 // g, axis=-1)
        y[~np.any(x, axis=-1)] = 0          # missing components stay exactly zero
        s = up / 100
        state_dict['X'] = (y.astype(x.dtype), metadata)
        metadata[ARR] = metadata[ARR] * s
        metadata['trace_first_arrival_sample'] = int(round(metadata['trace_first_arrival_sample'] * s))
        metadata['_stretch'] = s
        _mark(metadata, 'stretch')


class StretchNoise:
    """After TimeStretch, bury the stretched noise under real, unstretched noise.

    Adds same-station pre-pick noise (RealNoise's source) so the window's
    1-20 Hz pre-onset noise floor rises by rise_db: at 6 dB the real noise is
    3/4 of the noise power. Only on windows TimeStretch changed; goes right
    after OnsetWindow. The onset SNR drops by about rise_db, which is why
    TimeStretch only takes clips at or above its min_snr_db.
    """

    def __init__(self, real_noise, rise_db=6.0):
        self.real_noise, self.rise = real_noise, rise_db

    def __call__(self, state_dict):
        x, metadata = state_dict['X']
        on = metadata[ARR][(metadata[ARR] >= 0) & (metadata[ARR] < x.shape[-1])]
        if '_stretch' not in metadata or not on.size:
            return
        k = int(on.min())
        noise = self.real_noise._noise(metadata, x.shape[-1])
        old, nf = noise_floor(x[0], k), band_rms(noise[0]) if noise is not None else 0.0
        if not (old and old > 0 and nf > 0):
            return
        scale = old * np.sqrt(10 ** (self.rise / 10) - 1) / nf
        noise[x.std(axis=-1) == 0] = 0
        state_dict['X'] = ((x + scale * noise).astype(x.dtype), metadata)
        _mark(metadata, 'stretch_noise')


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
    """Two output channels: first arrival (one peak per onset) and noise = 1 - it.

    With eq_class, a third channel marks the earthquake P (metadata '_eq_k',
    set by EqNegative / EqOverlay / EqWindow) with a box from eq_pre_s before
    it to eq_box_s after it, cosine-tapered at both ends.  The first arrival
    wins where they overlap, and noise = 1 - first arrival - earthquake.
    Channel order (P, noise, E) keeps noise at index 1.

    shape 'gaussian' uses sigma_s; 'triangle' rises linearly to 1 at the onset
    over half_width_s.  The default half_width_s = 1.2 s gives the triangle
    the same full width at half maximum as the sigma_s = 0.5 s Gaussian, so the
    two shapes can be compared at equal width.  Both are wider than PhaseNet's
    0.1 s: the analyst picks are stored to the whole second, and su onsets are
    emergent.
    """

    SHAPES = ('gaussian', 'triangle')

    def __init__(self, sigma_s=0.5, shape='gaussian', half_width_s=1.2, key=('X', 'y'),
                 eq_class=False, eq_pre_s=0.5, eq_box_s=5.0, eq_taper_s=1.0):
        self.eq_class = eq_class
        self.eq_pre, self.eq_box, self.eq_taper = eq_pre_s * SR, eq_box_s * SR, eq_taper_s * SR
        if shape not in self.SHAPES:
            raise ValueError(f'label shape {shape!r} not in {self.SHAPES}')
        self.shape, self.key = shape, key
        self.sigma, self.half_width = sigma_s * SR, half_width_s * SR
        self.reach = 4 * self.sigma if shape == 'gaussian' else self.half_width

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]
        t = np.arange(x.shape[-1])
        p = np.zeros(x.shape[-1])
        for a in metadata[ARR]:
            if -self.reach < a < x.shape[-1] + self.reach:
                if self.shape == 'gaussian':
                    q = np.exp(-0.5 * ((t - a) / self.sigma) ** 2)
                else:
                    q = np.clip(1 - np.abs(t - a) / self.half_width, 0, None)
                p = np.maximum(p, q)
        if not self.eq_class:
            state_dict[self.key[1]] = (np.stack([p, 1 - p]).astype(np.float32), metadata)
            return
        e = np.zeros(x.shape[-1])
        k = metadata.get('_eq_k')
        if k is not None and ('eq_negative' in metadata.get(AUGS, ())
                              or 'eq_overlay' in metadata.get(AUGS, ())
                              or 'eq_window' in metadata.get(AUGS, ())):
            a, b = k - self.eq_pre, k + self.eq_box
            ramp = lambda d: 0.5 - 0.5 * np.cos(np.pi * np.clip(d / self.eq_taper, 0, 1))
            e = np.minimum(ramp(t - a + self.eq_taper), ramp(b - t))
            e = np.minimum(e, 1 - p)
        state_dict[self.key[1]] = (np.stack([p, 1 - p - e, e]).astype(np.float32), metadata)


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


def noise_bank(metadata, idx=None):
    """Traces per (network, station), from `idx` (default: the train split, so
    val/test never leak into training)."""
    pool = metadata[metadata.split == 'train'] if idx is None else metadata.loc[idx]
    return {k: g.index.to_list()
            for k, g in pool.groupby(['station_network_code', 'station_code'])}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def labeller(lab):
    return FirstArrivalLabeller(sigma_s=lab['sigma_s'], shape=lab.get('shape', 'gaussian'),
                                half_width_s=lab.get('half_width_s', 1.2),
                                eq_class=lab.get('eq_class', False),
                                eq_pre_s=lab.get('eq_pre_s', 0.5),
                                eq_box_s=lab.get('eq_box_s', 5.0),
                                eq_taper_s=lab.get('eq_taper_s', 1.0))


class ReseedPerTrace:
    """Reset the shared augmentation Generator from the trace name (and a seed)
    before each sample, so an augmented val/test window is the same in every
    epoch, worker and model."""

    def __init__(self, rng, seed=0):
        self.rng, self.seed = rng, int(seed or 0)

    def __call__(self, state_dict):
        _, metadata = state_dict['X']
        self.rng.bit_generator.state = np.random.PCG64(
            (_trace_seed(metadata), self.seed)).state


def build_pipeline(dataset, split, cfg, seed=None, eq_bank=None, augment_eval=False, pool=None):
    """Augmentation list for a GenericGenerator over `dataset` (full, unsplit).

    eq_bank (eq_bank.load_bank()) enables the earthquake steps when
    cfg['augment']['earthquake'] has non-zero p; train draws only from the
    bank's train split.

    augment_eval: val/test windows get the same augmentation as train (Marine,
    2026-10-12: train and dev must share one distribution), fixed per trace.
    Every source is held out: donors and real noise from that split, earthquakes
    from the bank's dev split (it has no test split).
    pool: dataset indices that donors and real noise may come from (default:
    the whole split), e.g. one volcano's traces."""
    rng = np.random.default_rng(seed)
    w, lab = cfg['window'], cfg['label']
    window_len = int(w['length_s'] * SR)
    tail = [sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type='std'),
            labeller(lab),
            sbg.ChangeDtype(np.float32)]
    if split != 'train' and not augment_eval:
        return [CollectArrivals(),
                OnsetWindow(window_len, int(w['margin_s'] * SR), p_noise=w['p_noise'],
                            noise_gap_s=w['noise_gap_s'], deterministic=True)] + tail

    a = cfg['augment']
    meta = dataset.metadata
    pool_idx = meta.index[meta.split == split].to_numpy() if pool is None else np.asarray(pool)
    scr = a['event_stack'].get('donor_screen', {})
    cache = scr.get('cache') if split == 'train' else None   # the cache holds train traces only
    if cache and not os.path.isabs(cache):
        cache = os.path.join(str(dataset.path), cache)
    donors = clean_donors(dataset, pool_idx, scr.get('burst', 3.0),
                          scr.get('rel_amp', 0.2), cache)
    noise = RealNoise(dataset, noise_bank(meta, pool_idx), p=a['real_noise']['p'],
                      snr_db=tuple(a['real_noise']['snr_db']),
                      noise_gap_s=w['noise_gap_s'], rng=rng)
    tilt = a.get('spectral_tilt', {})
    tilt_steps = [SpectralTilt(p=tilt['p'], alpha=tuple(tilt.get('alpha', (0.5, 1.5))),
                               pivot_hz=tilt.get('pivot_hz', 4.0), ramp_s=tilt.get('ramp_s', 1.0),
                               rng=rng)] if tilt.get('p', 0) else []
    st = a.get('time_stretch', {})
    stretch_steps = [TimeStretch(p=st['p'], factor=tuple(st.get('factor', (0.5, 1.5))),
                                 max_hz=st.get('max_hz', 20.0), min_snr_db=st.get('min_snr_db', 20.0),
                                 rng=rng),
                     StretchNoise(noise, rise_db=st.get('noise_rise_db', 6.0))] if st.get('p', 0) else []
    eq_steps, eq = [], a.get('earthquake', {})
    if eq_bank is not None and (eq.get('p_negative', 0) or eq.get('p_overlay', 0)):
        by_sta = eq_bank_by_station(eq_bank.metadata, 'train' if split == 'train' else 'dev')
        eq_steps = [EqNegative(eq_bank, by_sta, p=eq.get('p_negative', 0), rng=rng),
                    EqOverlay(eq_bank, by_sta, p=eq.get('p_overlay', 0),
                              amp_ratio=tuple(eq.get('amp_ratio', (0.3, 3.0))),
                              guard_s=eq.get('guard_s', 3.0), rng=rng,
                              max_noise_ratio=eq.get('max_noise_ratio'))]
    return [ReseedPerTrace(rng, seed)] * (split != 'train') + [
        TagIndex(dataset),
        CollectArrivals(),
        EventStack(dataset, donors, p=a['event_stack']['p'],
                   delay_s=tuple(a['event_stack']['delay_s']),
                   amp_ratio=tuple(a['event_stack']['amp_ratio']),
                   taper_s=a['event_stack'].get('taper_s', 5.0), rng=rng),
        KeepClip(noise),
        *stretch_steps[:1],
        OnsetWindow(window_len, int(w['margin_s'] * SR), p_noise=w['p_noise'],
                    noise_gap_s=w['noise_gap_s'], rng=rng),
        *stretch_steps[1:],
        *tilt_steps,
        *eq_steps,
        noise,
        BandwidthSim(p=a['bandwidth']['p'], rates=tuple(a['bandwidth']['rates_hz']), rng=rng),
        ComponentDropout(p=a['component_dropout']['p'], rng=rng),
        Gaps(p=a['gaps']['p'], length_s=tuple(a['gaps']['length_s']), rng=rng),
        PolarityGain(p_flip=a['polarity_gain']['p_flip'],
                     gain_db=tuple(a['polarity_gain']['gain_db']), rng=rng),
    ] + tail


def build_eq_eval_pipeline(cfg):
    """Fixed earthquake windows from the bank's dev split, for dev eq_fp."""
    w, lab = cfg['window'], cfg['label']
    return [EqWindow(int(w['length_s'] * SR), deterministic=True),
            sbg.Normalize(demean_axis=-1, amp_norm_axis=-1, amp_norm_type='std'),
            labeller(lab),
            sbg.ChangeDtype(np.float32)]
