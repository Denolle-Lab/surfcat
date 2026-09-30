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
    drop = set(pd.read_csv(EXCLUDE).trace_name_original)
    d = load_dataset()
    assert not set(d.metadata.trace_name_original) & drop
    for i in [0, len(d) // 2, len(d) - 1]:
        _, m = d.get_sample(i)
        assert m['trace_name_original'] == d.metadata.trace_name_original[i]
