"""SuSpecPicker: shapes, SeisBench round trip, and the dev pick metrics."""
import numpy as np
import obspy
import torch

from surfcat.pick.model import SuSpecPicker, eq_peak_loss, first_arrival_loss
from surfcat.pick.train import pick_metrics


def test_output_is_per_sample_softmax():
    m = SuSpecPicker().eval()
    y = m(torch.randn(2, 3, 12000))
    assert y.shape == (2, 2, 12000)
    assert torch.allclose(y.sum(1), torch.ones(2, 12000), atol=1e-5)


def test_spectrogram_keeps_1_to_20_hz():
    m = SuSpecPicker()
    f = np.fft.rfftfreq(m.n_fft, 0.01)[m.bins.numpy()]
    assert f.min() >= 1 and f.max() <= 20
    assert m.spectrogram(torch.randn(1, 3, 12000)).shape == (1, 3, len(f), 1201)


def test_missing_components_do_not_break_forward():
    x = torch.randn(1, 3, 12000)
    x[:, 1:] = 0                                   # Z-only, as in 51% of the data
    assert torch.isfinite(SuSpecPicker().eval()(x)).all()


def test_label_position_is_not_shifted():
    """A model that learned a spike at sample k must output it at k: check the
    frame -> sample interpolation on a constant-logit head."""
    m = SuSpecPicker().eval()
    with torch.no_grad():
        m.out.weight.zero_()
        m.out.bias.copy_(torch.tensor([2.0, 0.0]))
    y = m(torch.randn(1, 3, 12000))
    assert torch.allclose(y[0, 0], y[0, 0, :1].expand(12000))


def test_save_load_and_annotate(tmp_path):
    m = SuSpecPicker().eval()
    m.save(str(tmp_path / 'm'))
    m2 = SuSpecPicker.load(str(tmp_path / 'm')).eval()
    x = torch.randn(1, 3, 12000)
    assert torch.allclose(m(x), m2(x), atol=1e-6)
    st = obspy.Stream([obspy.Trace(np.random.randn(30000).astype('f4'),
                                   header=dict(station='AAA', channel='HH' + c,
                                               sampling_rate=100)) for c in 'ZNE'])
    ann = m2.annotate(st)
    assert {tr.stats.channel for tr in ann} == {'SuSpecPicker_P', 'SuSpecPicker_N'}


def test_loss_is_zero_for_a_perfect_prediction():
    y = torch.zeros(1, 2, 100)
    y[:, 1] = 1
    logits = torch.stack([torch.full((1, 100), -50.0), torch.full((1, 100), 50.0)], 1)
    assert first_arrival_loss(logits, y).item() < 1e-6


def test_pick_metrics():
    p = np.zeros((4, 1000))
    p[0, 500] = 0.9          # hit, 0.5 s early
    p[1, 100] = 0.9          # miss: 4 s off
    p[2, 300] = 0.1          # below threshold
    p[3, 200] = 0.9          # noise window: false pick
    onset = np.array([550, 500, 300, -1])
    r = pick_metrics(p, onset, 0.3, 200)
    assert r['recall'] == 1 / 3 and r['precision'] == 1 / 3
    assert abs(r['mae_s'] - 0.5) < 1e-9 and r['noise_fp'] == 1.0


def _logits_with_peak(at, p, n=1000):
    """(1, 2, n) logits: P probability ~0 everywhere except p at sample `at`."""
    lp = torch.full((1, n), -20.0)
    lp[0, at] = float(np.log(p / (1 - p)))
    return torch.stack([lp, torch.zeros(1, n)], 1).requires_grad_()


def test_eq_peak_loss_charges_the_highest_masked_sample():
    mask = torch.zeros(1, 1000, dtype=torch.bool)
    mask[0, 400:] = True
    inside = eq_peak_loss(_logits_with_peak(600, 0.9), mask)
    outside = eq_peak_loss(_logits_with_peak(100, 0.9), mask)
    assert abs(inside.item() - (-np.log(0.1))) < 1e-4
    assert outside.item() < 1e-6


def test_eq_peak_loss_ignores_windows_without_earthquake():
    logits = _logits_with_peak(600, 0.9)
    loss = eq_peak_loss(logits, torch.zeros(1, 1000, dtype=torch.bool))
    assert loss.item() == 0
    loss.backward()
    assert logits.grad is not None and not logits.grad.any()


def test_eq_peak_loss_pushes_the_peak_down():
    logits = _logits_with_peak(600, 0.9)
    eq_peak_loss(logits, torch.ones(1, 1000, dtype=torch.bool)).backward()
    assert logits.grad[0, 0, 600] > 0          # gradient descent lowers P there
    assert logits.grad[0, 0, :600].abs().max() < 1e-6


def test_three_class_output_and_round_trip(tmp_path):
    m = SuSpecPicker(n_classes=3).eval()
    assert m.labels == 'PNE'
    y = m(torch.randn(1, 3, 12000))
    assert y.shape == (1, 3, 12000)
    m.save(str(tmp_path / 'm3'))
    assert SuSpecPicker.load(str(tmp_path / 'm3')).n_classes == 3


def test_add_eq_class_keeps_p_and_noise_nearly_unchanged():
    torch.manual_seed(0)
    m = SuSpecPicker().eval()
    x = torch.randn(1, 3, 12000)
    with torch.no_grad():
        before = m(x)
        after = m.add_eq_class()(x)
    assert after.shape[1] == 3 and m.labels == 'PNE'
    assert torch.allclose(after[:, 0], before[:, 0], atol=0.02)
    assert after[:, 2].max() < 0.02
