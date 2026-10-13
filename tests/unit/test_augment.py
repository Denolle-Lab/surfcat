"""Augmentations on synthetic clips: labels follow the onset, nothing leaks."""
import os

import numpy as np
import pandas as pd
import pytest

from surfcat.pick import augment as A
from surfcat.pick.training_set import PICK_SAMPLE, N_SAMPLES, to_grid

SR = 100


def clip(onset=PICK_SAMPLE, n=N_SAMPLES, comps=3, seed=0, snr=10.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(3, n)).astype(np.float32)
    t = np.arange(n - onset)
    x[:, onset:] += snr * np.sin(2 * np.pi * 5 * t / SR) * np.exp(-t / (20 * SR))
    x[comps:] = 0
    return x


def meta(**kw):
    m = dict(trace_first_arrival_sample=PICK_SAMPLE, trace_other_arrival_samples=np.nan,
             trace_name='bucket0$0', station_network_code='UW', station_code='AAA',
             trace_sampling_rate_native_hz=100.0)
    m.update(kw)
    return m


def run(steps, x, m):
    state = {'X': (x, m)}
    for s in steps:
        s(state)
    return state


def test_window_moves_label_with_onset():
    rng = np.random.default_rng(0)
    positions = []
    for _ in range(200):
        s = run([A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, rng=rng),
                 A.FirstArrivalLabeller(0.5)], clip(), meta())
        x, m = s['X']
        y = s['y'][0][0]
        assert x.shape == (3, 12000)
        assert abs(int(np.argmax(y)) - PICK_SAMPLE + m['_window_start']) <= 1
        positions.append(int(np.argmax(y)))
    positions = np.array(positions)
    assert positions.min() >= 200 and positions.max() <= 11800
    assert np.ptp(positions) > 8000                 # onset really moves


def test_noise_window_has_no_onset_and_clears_other_arrivals():
    rng = np.random.default_rng(1)
    m = meta(trace_other_arrival_samples='9000')
    for _ in range(50):
        s = run([A.CollectArrivals(), A.OnsetWindow(3000, 200, p_noise=1.0, rng=rng),
                 A.FirstArrivalLabeller(0.5)], clip(), dict(m))
        assert s['y'][0][0].max() < 1e-3
        assert s['X'][1]['_window_start'] + 3000 <= 9000 - 1000


def test_other_arrival_is_labelled():
    s = run([A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, deterministic=True),
             A.FirstArrivalLabeller(0.5)], clip(), meta(trace_other_arrival_samples='19000'))
    x, m = s['X']
    y = s['y'][0][0]
    peaks = [i for i in range(1, 11999) if y[i] > 0.99 and y[i] >= y[i - 1] and y[i] >= y[i + 1]]
    starts = m['_window_start']
    expected = [a - starts for a in (PICK_SAMPLE, 19000) if 0 <= a - starts < 12000]
    assert len(peaks) == len(expected)


def test_validation_window_is_deterministic():
    w = A.OnsetWindow(12000, 200, p_noise=0.1, deterministic=True)
    starts = {run([A.CollectArrivals(), w], clip(), meta())['X'][1]['_window_start']
              for _ in range(5)}
    assert len(starts) == 1


def test_real_noise_hits_target_snr_and_only_lowers():
    rng = np.random.default_rng(2)
    x = clip(snr=30.0)
    ds = type('D', (), {'get_sample': lambda self, i: (clip(seed=5, snr=30.0), meta())})()
    rn = A.RealNoise(ds, {('UW', 'AAA'): [7]}, p=1.0, snr_db=(5.0, 5.0), rng=rng)
    s = run([A.CollectArrivals(), A.KeepClip(rn), A.OnsetWindow(12000, 3000, p_noise=0, rng=rng)],
            x, meta())
    before = rn.snr_db_of(s['X'][0][0], int(s['X'][1][A.ARR][0]))
    rn(s)
    after = rn.snr_db_of(s['X'][0][0], int(s['X'][1][A.ARR][0]))
    assert before > 10 and abs(after - 5.0) < 1.5
    rn.snr_db = (60.0, 60.0)                         # above current: no-op
    y0 = s['X'][0].copy()
    rn(s)
    assert np.array_equal(y0, s['X'][0])


def test_noise_bank_is_train_only():
    m = pd.DataFrame({'split': ['train', 'dev', 'test', 'train'],
                      'station_network_code': ['UW'] * 4, 'station_code': ['AAA'] * 4})
    assert A.noise_bank(m) == {('UW', 'AAA'): [0, 3]}


def test_bandwidth_sim_removes_high_frequencies():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3, 12000)).astype(np.float32)
    s = {'X': (x, meta(_augs=()))}
    A.BandwidthSim(p=1.0, rates=(40,), rng=rng)(s)
    y = s['X'][0]
    f = np.fft.rfftfreq(12000, 1 / SR)
    spec = np.abs(np.fft.rfft(y[0])) ** 2
    assert y.shape == x.shape
    assert spec[f > 22].sum() < 0.01 * spec[f < 18].sum()


def test_bandwidth_sim_skips_low_native_rate():
    x = np.random.default_rng(4).normal(size=(3, 1000)).astype(np.float32)
    s = {'X': (x.copy(), meta(trace_sampling_rate_native_hz=50.0))}
    A.BandwidthSim(p=1.0)(s)
    assert np.array_equal(s['X'][0], x)


def test_component_dropout_zeroes_horizontals_only():
    x = clip()[:, :1000]
    s = {'X': (x.copy(), meta(_augs=()))}
    A.ComponentDropout(p=1.0)(s)
    assert np.array_equal(s['X'][0][0], x[0]) and not s['X'][0][1:].any()


def test_gaps_avoid_onsets():
    rng = np.random.default_rng(5)
    for _ in range(100):
        x = np.ones((3, 3000), dtype=np.float32)
        m = meta(_augs=())
        m[A.ARR] = np.array([1500.0])
        A.Gaps(p=1.0, length_s=(5, 10), keep_s=2.0, rng=rng)({'X': (x, m)})
        assert x[:, 1300:1701].all()


def test_event_stack_labels_both_onsets():
    rng = np.random.default_rng(6)
    ds = type('D', (), {'get_sample': lambda self, i: (clip(seed=9), meta())})()
    s = run([A.CollectArrivals(), A.EventStack(ds, [0], p=1.0, delay_s=(20, 20), rng=rng)],
            clip(), meta())
    assert list(s['X'][1][A.ARR]) == [PICK_SAMPLE, PICK_SAMPLE + 2000]


def test_event_stack_keeps_donor_extra_picks_labelled():
    rng = np.random.default_rng(6)
    dm = meta(trace_other_arrival_samples=str(PICK_SAMPLE + 1500))
    ds = type('D', (), {'get_sample': lambda self, i: (clip(seed=9), dict(dm))})()
    s = run([A.CollectArrivals(), A.EventStack(ds, [0], p=1.0, delay_s=(20, 20), rng=rng)],
            clip(), meta())
    assert list(s['X'][1][A.ARR]) == [PICK_SAMPLE, PICK_SAMPLE + 2000, PICK_SAMPLE + 3500]


@pytest.mark.parametrize('shape', ['gaussian', 'triangle'])
def test_label_shapes_peak_at_onset_with_equal_fwhm(shape):
    x = np.zeros((3, 2000), dtype=np.float32)
    m = meta(_augs=())
    m[A.ARR] = np.array([1000.0])
    s = {'X': (x, m)}
    A.FirstArrivalLabeller(sigma_s=0.5, shape=shape, half_width_s=1.2)(s)
    p, n = s['y'][0]
    assert p.argmax() == 1000 and p[1000] == pytest.approx(1.0)
    assert np.allclose(p + n, 1)
    fwhm = (p >= 0.5).sum() / SR
    assert fwhm == pytest.approx(1.18, abs=0.04)   # sample count includes both ends
    if shape == 'triangle':
        assert p[880] == 0 and p[1120] == 0


def test_label_shape_rejects_unknown():
    with pytest.raises(ValueError):
        A.FirstArrivalLabeller(shape='box')


def test_event_stack_fades_donor_edge():
    """No step where the shifted donor starts: it ramps up from zero over taper_s."""
    rng = np.random.default_rng(6)
    donor = np.ones((3, N_SAMPLES), dtype=np.float32)
    ds = type('D', (), {'get_sample': lambda self, i: (donor.copy(), meta())})()
    x = clip(snr=0.0)                             # noise only, so no component counts as missing
    x0 = x.copy()
    s = run([A.CollectArrivals(),
             A.EventStack(ds, [0], p=1.0, delay_s=(20, 20), amp_ratio=(1, 1), taper_s=5,
                          rng=rng)], x, meta())
    added = (s['X'][0][0] - x0[0]) / (s['X'][0][0] - x0[0])[-1]
    edge = 2000                                   # donor starts at its shift
    assert np.abs(added[:edge]).max() < 1e-6
    assert abs(added[edge]) < 1e-6 and added[edge + 250] < added[edge + 499]
    assert np.abs(np.diff(added[edge - 5:edge + 600])).max() < 0.01
    assert added[edge + 500:] == pytest.approx(1.0, abs=1e-4)


def test_clean_donors_drops_pre_onset_burst(tmp_path):
    clean = clip(seed=1)
    dirty = clip(seed=2)
    t = np.arange(800)
    dirty[:, PICK_SAMPLE - 5000:PICK_SAMPLE - 4200] += 6 * np.sin(2 * np.pi * 5 * t / SR)
    flat = np.zeros_like(clean)
    xs = {0: clean, 1: dirty, 2: flat}
    ds = type('D', (), {'get_sample': lambda self, i: (xs[i], meta(trace_name=f'b${i}')),
                        'metadata': pd.DataFrame({'trace_name': [f'b${i}' for i in xs]})})()
    cache = str(tmp_path / 'screen.csv')
    assert list(A.clean_donors(ds, [0, 1, 2], cache=cache)) == [0]
    # cached features, new thresholds: a loose screen lets the dirty donor back in
    assert list(A.clean_donors(ds, [0, 1, 2], rel_amp=5.0, cache=cache)) == [0, 1]


@pytest.mark.parametrize('native', [50.0, 40.0, 125.0, 200.0])
def test_to_grid_keeps_onset_at_pick_sample(native):
    """The sampling-rate bug: the onset must land on the 100 Hz pick sample."""
    from obspy import Stream, Trace, UTCDateTime
    t0 = UTCDateTime(2020, 1, 1)
    n = int(600 * native) + 1
    d = np.zeros(n)
    k = int(180 * native)
    d[k:] = 1.0
    tr = Trace(d, header={'sampling_rate': native, 'starttime': t0, 'channel': 'EHZ'})
    grid, sr, gap = to_grid(Stream([tr]), t0)
    step = int(np.argmax(np.diff(grid[0]))) + 1
    assert sr == native and gap < 0.001
    assert abs(step - PICK_SAMPLE) <= 2


def test_load_dataset_drops_excluded_and_reads_by_position(tmp_path):
    from surfcat.pick.training_set import DATASET, EXCLUDE, load_dataset
    if not os.path.exists(os.path.join(DATASET, 'metadata.csv')):
        pytest.skip('dataset not built')
    drop = set().union(*(pd.read_csv(p).trace_name_original for p in EXCLUDE))
    d = load_dataset()
    assert not set(d.metadata.trace_name_original) & drop
    for i in [0, len(d) // 2, len(d) - 1]:
        _, m = d.get_sample(i)
        assert m['trace_name_original'] == d.metadata.trace_name_original[i]


def eq_clip(n=24000, p=9000, seed=3):
    rng = np.random.default_rng(seed)
    y = 0.1 * rng.normal(size=(3, n))
    t = np.arange(n - p)
    y[:, p:] += 20 * np.sin(2 * np.pi * 8 * t / SR) * np.exp(-t / (5 * SR))
    return y.astype(np.float32)


def eq_ds(**kw):
    m = dict(trace_p_arrival_sample=9000, trace_name='eq0', station_network_code='UW',
             station_code='AAA', trace_sampling_rate_native_hz=100.0, **kw)
    return type('B', (), {'get_sample': lambda self, i: (eq_clip(), dict(m))})()


def test_eq_negative_clears_onsets_and_keeps_window_length():
    rng = np.random.default_rng(1)
    steps = [A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, rng=rng),
             A.EqNegative(eq_ds(), {('UW', 'AAA'): np.array([0])}, p=1.0, rng=rng),
             A.FirstArrivalLabeller()]
    for _ in range(20):
        s = run(steps, clip(), meta())
        x, m = s['X']
        assert x.shape == (3, 12000) and m[A.ARR].size == 0
        assert s['y'][0][0].max() == 0
        k = m['_eq_k']
        assert -3000 <= k <= 9000
        if k > 100:   # the earthquake P really is at k
            assert np.abs(x[0, k + 50:k + 150]).max() > 5 * np.abs(x[0, :k - 50]).max()


def test_eq_overlay_labels_only_su_onset_and_respects_guard():
    rng = np.random.default_rng(2)
    steps = [A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, rng=rng),
             A.EqOverlay(eq_ds(), {('UW', 'AAA'): np.array([0])}, p=1.0, guard_s=3, rng=rng)]
    fired = 0
    for _ in range(30):
        x0 = clip()
        s = run(steps, x0, meta())
        m = s['X'][1]
        assert m[A.ARR].size == 1
        if 'eq_overlay' in m[A.AUGS]:
            fired += 1
            assert abs(m['_eq_k'] - m[A.ARR][0]) > 300
            assert 0.3 <= m['_eq_ratio'] <= 3.0
    assert fired > 20


def test_eq_overlay_keeps_missing_components_missing():
    rng = np.random.default_rng(4)
    steps = [A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, rng=rng),
             A.EqOverlay(eq_ds(), {('UW', 'AAA'): np.array([0])}, p=1.0, rng=rng)]
    s = run(steps, clip(comps=1), meta())
    assert not np.any(s['X'][0][1:])


def test_eq_window_is_deterministic_per_trace():
    a = run([A.EqWindow(12000)], eq_clip(), dict(trace_p_arrival_sample=9000, trace_name='x'))
    b = run([A.EqWindow(12000)], eq_clip(), dict(trace_p_arrival_sample=9000, trace_name='x'))
    assert a['X'][1]['_eq_k'] == b['X'][1]['_eq_k']
    assert np.array_equal(a['X'][0], b['X'][0])


def test_glitch_scores_flag_spike_and_step_not_earthquake():
    from surfcat.pick.eq_bank import glitch_scores
    eq = eq_clip()[0].astype(float)
    spike = eq.copy(); spike[3000] = 500.0
    step = eq.copy(); step[3000:6000] += 50.0
    s_eq, a_eq = glitch_scores(eq)
    assert s_eq < 7 and a_eq < 0.97
    assert glitch_scores(spike)[0] >= 7
    assert glitch_scores(step)[1] >= 0.97


def test_eq_penalty_mask():
    n = 12000
    assert not A.eq_penalty_mask({A.AUGS: (), A.ARR: np.array([5000.])}, n).any()
    assert A.eq_penalty_mask({A.AUGS: ('eq_negative',), A.ARR: np.array([])}, n).all()
    assert A.eq_penalty_mask({A.AUGS: ('eq_window',)}, n).all()
    m = A.eq_penalty_mask({A.AUGS: ('eq_overlay',), '_eq_k': 3000, A.ARR: np.array([8000.])},
                          n, guard_s=3, pre_s=2)
    assert not m[:2800].any() and m[2800:7700].all()
    assert not m[7700:8301].any() and m[8301:].all()
    m = A.eq_penalty_mask({A.AUGS: ('eq_overlay',), '_eq_k': -2000, A.ARR: np.array([500.])},
                          n, guard_s=3, pre_s=2)
    assert m[:200].all() and not m[200:801].any() and m[801:].all()


def test_eq_negative_window_is_fully_masked():
    rng = np.random.default_rng(1)
    steps = [A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, rng=rng),
             A.EqNegative(eq_ds(), {('UW', 'AAA'): np.array([0])}, p=1.0, rng=rng)]
    x, m = run(steps, clip(), meta())['X']
    assert A.eq_penalty_mask(m, x.shape[-1]).all()


def test_eq_class_label_boxes_eq_p_and_sums_to_one():
    n, k = 12000, 3000
    md = {A.ARR: np.array([8000.0]), A.AUGS: ('eq_overlay',), '_eq_k': k}
    st = {'X': (np.zeros((3, n)), md)}
    A.FirstArrivalLabeller(eq_class=True, eq_box_s=5.0)(st)
    y = st['y'][0]
    assert y.shape == (3, n)
    assert np.allclose(y.sum(0), 1)
    assert y[2, k + 100] == 1 and y[2, k + 600] == 0 and y[2, k - 200] == 0
    assert y[0, 8000] == 1 and y[2, 8000] == 0


def test_eq_class_label_is_zero_without_earthquake():
    md = {A.ARR: np.array([5000.0])}
    st = {'X': (np.zeros((3, 12000)), md)}
    A.FirstArrivalLabeller(eq_class=True)(st)
    assert st['y'][0][2].max() == 0


def test_eq_overlay_noise_cap_limits_added_noise():
    noisy = eq_clip()
    noisy += 5.0 * np.random.default_rng(9).normal(size=noisy.shape).astype(np.float32)
    m = dict(trace_p_arrival_sample=9000, trace_name='eq0', station_network_code='UW',
             station_code='AAA', trace_sampling_rate_native_hz=100.0)
    bank = type('B', (), {'get_sample': lambda self, i: (noisy.copy(), dict(m))})()
    for cap, expect_capped in [(None, False), (1.0, True)]:
        rng = np.random.default_rng(5)
        win = [A.CollectArrivals(), A.OnsetWindow(12000, 200, p_noise=0, rng=rng)]
        ov = A.EqOverlay(bank, {('UW', 'AAA'): np.array([0])}, p=1.0, rng=rng, max_noise_ratio=cap)
        checked = 0
        for _ in range(20):
            s = run(win, clip(), meta())
            x0, md = s['X'][0].copy(), s['X'][1]
            ov(s)
            if 'eq_overlay' not in md.get(A.AUGS, ()):
                continue
            onset, k = int(md[A.ARR][0]), md['_eq_k']
            added = s['X'][0][0] - x0[0]
            ratio = A.band_rms(added[:k - 300]) / A.noise_floor(x0[0], onset) if k > 1000 else None
            assert md.get('_eq_capped', False) == expect_capped
            if cap is not None and ratio is not None:
                assert ratio <= 1.1 * cap
                checked += 1
        if cap is not None:
            assert checked > 3


def _tilt_window(onset=6000, n=12000, comps=3):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, n)).astype(np.float32)
    t = np.arange(n - onset)
    x[:, onset:] += 10 * (np.sin(2 * np.pi * 3 * t / SR) + np.sin(2 * np.pi * 12 * t / SR) / 4) * np.exp(-t / (20 * SR))
    x[comps:] = 0
    return x, {A.ARR: np.array([onset]), '_augs': ()}


def test_spectral_tilt_raises_high_frequencies_after_onset_only():
    x, m = _tilt_window()
    s = {'X': (x.copy(), m)}
    A.SpectralTilt(p=1.0, alpha=(1.0, 1.0), rng=np.random.default_rng(0))(s)
    y = s['X'][0]
    assert y.shape == x.shape and 'tilt' in m['_augs']
    np.testing.assert_array_equal(y[:, :6000 - 100], x[:, :6000 - 100])   # noise before the ramp untouched
    f = np.fft.rfftfreq(1000, 1 / SR)
    ratio = lambda z: (np.abs(np.fft.rfft(z[0, 6000:7000])) ** 2)[(f > 10) & (f < 14)].sum() / \
        (np.abs(np.fft.rfft(z[0, 6000:7000])) ** 2)[(f > 2) & (f < 4)].sum()
    assert ratio(y) > 4 * ratio(x)
    assert np.isclose(A.band_rms(y[0, 6000:7000]), A.band_rms(x[0, 6000:7000]), rtol=0.05)


def test_spectral_tilt_skips_noise_windows_and_keeps_missing_components_zero():
    x, m = _tilt_window(comps=1)
    s = {'X': (x.copy(), m)}
    A.SpectralTilt(p=1.0, rng=np.random.default_rng(0))(s)
    assert not s['X'][0][1:].any()
    x2, m2 = _tilt_window()
    m2[A.ARR] = np.array([-1])
    s2 = {'X': (x2.copy(), m2)}
    A.SpectralTilt(p=1.0, rng=np.random.default_rng(0))(s2)
    np.testing.assert_array_equal(s2['X'][0], x2)


def _stretch_clip(onset=20000, n=60000, comps=3, amp=100.0):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, n)).astype(np.float32)
    t = np.arange(n - onset)
    x[:, onset:] += amp * np.sin(2 * np.pi * 4 * t / SR) * np.exp(-t / (20 * SR))
    x[comps:] = 0
    return x, {A.ARR: np.array([onset, onset + 9000.]), 'trace_first_arrival_sample': onset, '_augs': ()}


def test_time_stretch_compresses_duration_raises_frequency_and_moves_arrivals():
    x, m = _stretch_clip(comps=1)
    s = {'X': (x.copy(), m)}
    A.TimeStretch(p=1.0, factor=(0.5, 0.5), rng=np.random.default_rng(0))(s)
    y = s['X'][0]
    assert m['_stretch'] == 0.5 and 'stretch' in m['_augs']
    assert y.shape == (3, 30000) and not y[1:].any()
    np.testing.assert_array_equal(m[A.ARR], [10000, 14500])
    assert m['trace_first_arrival_sample'] == 10000
    _, dom = A.TimeStretch.onset_stats(y[0].astype(float), 10000)
    assert abs(dom - 8.0) < 0.5


def test_time_stretch_respects_snr_gate_and_max_hz():
    x, m = _stretch_clip(amp=1.0)                       # SNR well below 20 dB: untouched
    s = {'X': (x.copy(), m)}
    A.TimeStretch(p=1.0, rng=np.random.default_rng(0))(s)
    np.testing.assert_array_equal(s['X'][0], x)
    for seed in range(20):                              # 4 Hz onset, max_hz 10 -> s >= 0.4 never below
        x, m = _stretch_clip()
        s = {'X': (x, m)}
        A.TimeStretch(p=1.0, factor=(0.2, 1.0), max_hz=10.0, rng=np.random.default_rng(seed))(s)
        assert m['_stretch'] >= 0.39


def test_stretch_noise_raises_noise_floor_by_rise_db():
    x, m = _stretch_clip(n=12000, onset=6000)
    m['_stretch'] = 0.5

    class Src:
        def _noise(self, metadata, length):
            return np.random.default_rng(1).normal(size=(3, length)) * 7.0

    s = {'X': (x.copy(), m)}
    A.StretchNoise(Src(), rise_db=6.0)(s)
    y = s['X'][0]
    rise = 20 * np.log10(A.noise_floor(y[0], 6000) / A.noise_floor(x[0], 6000))
    assert abs(rise - 6.0) < 0.5 and 'stretch_noise' in m['_augs']
    m2 = {A.ARR: np.array([6000.]), '_augs': ()}                 # not stretched: untouched
    s2 = {'X': (x.copy(), m2)}
    A.StretchNoise(Src())(s2)
    np.testing.assert_array_equal(s2['X'][0], x)


def test_augmented_eval_window_is_fixed_per_trace():
    rng = np.random.default_rng(0)
    steps = [A.ReseedPerTrace(rng, 0), A.CollectArrivals(),
             A.OnsetWindow(12000, 200, p_noise=0.1, rng=rng),
             A.Gaps(p=1.0, length_s=(0.5, 10), rng=rng), A.PolarityGain(rng=rng)]
    a = run(steps, clip(), meta())['X'][0]
    rng.random(17)                      # other samples in between move the shared generator
    b = run(steps, clip(), meta())['X'][0]
    c = run(steps, clip(), meta(trace_name='bucket0$1'))['X'][0]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
