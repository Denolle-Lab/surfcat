"""Spectrogram-input first-arrival picker for su events, as a SeisBench model.

Marine's design (2026-09-24): trained from scratch, spectrogram in, two
outputs (first arrival, noise), surface events only, usable through
SeisBench.  The spectrogram is computed inside the model, so the model takes
the same raw 3C window as PhaseNet and `annotate()` / `classify()` work on
any obspy Stream.

    3C waveform, 120 s at 100 Hz, std-normalised per component
      -> log power STFT per component, kept to fmin-fmax (1-20 Hz: EHZ and
         HHZ are both roughly flat there, so no response removal)
      -> 2D conv encoder that pools frequency only
      -> 1D U-Net over STFT frames with a bidirectional GRU at the bottleneck
         (su onsets are emergent: the model needs minutes of context)
      -> 2 logits per frame, interpolated back to one value per sample

Output channel 0 is the first arrival (P or S, whichever the analyst picked
first) and is labelled "P" for SeisBench; channel 1 is noise.  With
n_classes=3 a channel 2 "E" marks earthquake P onsets: a reject class so an
earthquake can be confidently "not su" without being called noise.  Its
timing is never used.  This matches augment.FirstArrivalLabeller.
"""
from typing import Any

import numpy as np
import seisbench.util as sbu
import torch
import torch.nn as nn
import torch.nn.functional as F
from seisbench.models.base import WaveformModel


def _block2d(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


def _block1d(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding='same', bias=False), nn.BatchNorm1d(c_out), nn.ReLU(),
        nn.Conv1d(c_out, c_out, k, padding='same', bias=False), nn.BatchNorm1d(c_out), nn.ReLU())


class SuSpecPicker(WaveformModel):
    """First-arrival picker for surface events on a band-limited spectrogram.

    :param n_fft: STFT window in samples (128 = 1.28 s, 0.78 Hz bins)
    :param hop: STFT hop in samples; the network's time step (10 = 0.1 s)
    :param fmin, fmax: frequency band kept, Hz
    :param enc_filters: channels of the 2D encoder blocks; each halves frequency
    :param unet_filters: channels per level of the 1D U-Net; each level halves time
    :param gru: hidden size per direction of the bottleneck GRU (0 = none)
    :param n_classes: 2 (first arrival, noise) or 3 (+ earthquake onset)
    :param dropout: dropout after every 1D U-Net block and on the GRU branch (0 = none)
    """

    _annotate_args = WaveformModel._annotate_args.copy()
    _annotate_args['*_threshold'] = ('Detection threshold for the first arrival', 0.3)
    _annotate_args['blinding'] = ('Prediction samples discarded on each side of a window',
                                  (500, 500))
    _annotate_args['overlap'] = (_annotate_args['overlap'][0], 6000)

    def __init__(self, in_samples=12000, sampling_rate=100, n_fft=128, hop=10,
                 fmin=1.0, fmax=20.0, enc_filters=(16, 32, 64),
                 unet_filters=(64, 96, 128, 160), kernel_size=7, gru=96, n_classes=2,
                 dropout=0.0, **kwargs):
        super().__init__(
            citation='surfcat su first-arrival picker (Kharita et al., in prep.)',
            in_samples=in_samples, output_type='array', pred_sample=(0, in_samples),
            labels='PNE'[:n_classes], sampling_rate=sampling_rate, **kwargs)
        self.n_fft, self.hop, self.fmin, self.fmax = n_fft, hop, fmin, fmax
        self.enc_filters, self.unet_filters = tuple(enc_filters), tuple(unet_filters)
        self.kernel_size, self.gru_size, self.n_classes = kernel_size, gru, n_classes
        self.dropout = dropout
        self.drop = nn.Dropout(dropout)  # no parameters: old checkpoints still load

        freqs = np.fft.rfftfreq(n_fft, 1 / sampling_rate)
        keep = np.flatnonzero((freqs >= fmin) & (freqs <= fmax))
        self.register_buffer('bins', torch.as_tensor(keep), persistent=False)
        self.register_buffer('window', torch.hann_window(n_fft), persistent=False)

        self.in_norm = nn.BatchNorm2d(3)
        enc, c, n_freq = [], 3, len(keep)
        for f in self.enc_filters:
            enc += [_block2d(c, f), nn.MaxPool2d((2, 1), ceil_mode=True)]
            c, n_freq = f, -(-n_freq // 2)
        self.encoder = nn.Sequential(*enc)
        self.squeeze = nn.Sequential(nn.Conv1d(c * n_freq, self.unet_filters[0], 1),
                                     nn.BatchNorm1d(self.unet_filters[0]), nn.ReLU())

        k = kernel_size
        self.down = nn.ModuleList()
        c = self.unet_filters[0]
        for f in self.unet_filters:
            self.down.append(_block1d(c, f, k))
            c = f
        self.gru = nn.GRU(c, gru, batch_first=True, bidirectional=True) if gru else None
        if gru:
            self.gru_out = nn.Conv1d(2 * gru, c, 1)
        self.up = nn.ModuleList()
        for f in reversed(self.unet_filters[:-1]):
            self.up.append(_block1d(c + f, f, k))
            c = f
        self.out = nn.Conv1d(c, n_classes, 1)

    def add_eq_class(self, bias=-4.0):
        """Grow a trained 2-class model to 3 classes for fine-tuning.  The
        earthquake row starts as a copy of the noise row with a large negative
        bias, so the P and noise outputs are unchanged at the start."""
        if self.n_classes == 3:
            return self
        old = self.out
        self.out = nn.Conv1d(old.in_channels, 3, 1).to(old.weight.device)
        with torch.no_grad():
            self.out.weight[:2] = old.weight
            self.out.bias[:2] = old.bias
            self.out.weight[2] = old.weight[1]
            self.out.bias[2] = old.bias[1] + bias
        self.n_classes, self.labels = 3, 'PNE'
        return self

    def spectrogram(self, x):
        """(B, 3, N) waveform -> (B, 3, n_bins, N // hop + 1) log power."""
        b, ch, n = x.shape
        s = torch.stft(x.reshape(b * ch, n).float(), self.n_fft, self.hop,
                       window=self.window, center=True, return_complex=True)
        p = s.abs().pow(2)[:, self.bins]
        return torch.log10(p + 1e-6).reshape(b, ch, len(self.bins), -1)

    def forward(self, x, logits=False):
        n = x.shape[-1]
        z = self.encoder(self.in_norm(self.spectrogram(x)))       # (B, C, F', T)
        z = self.squeeze(z.flatten(1, 2))                          # (B, C, T)

        skips = []
        for i, block in enumerate(self.down):
            if i:
                z = F.max_pool1d(z, 2, ceil_mode=True)
            z = self.drop(block(z))
            skips.append(z)
        if self.gru is not None:
            z = z + self.drop(self.gru_out(self.gru(z.transpose(1, 2))[0].transpose(1, 2)))
        for block, skip in zip(self.up, reversed(skips[:-1])):
            z = F.interpolate(z, size=skip.shape[-1], mode='linear', align_corners=False)
            z = self.drop(block(torch.cat([skip, z], dim=1)))

        # Frame i is centred on sample i * hop (center=True), so frames 0..T-1
        # span samples 0..(T-1) * hop.
        z = self.out(z)
        z = F.interpolate(z, size=(z.shape[-1] - 1) * self.hop + 1, mode='linear',
                          align_corners=True)
        if z.shape[-1] < n:
            z = F.pad(z, (0, n - z.shape[-1]), mode='replicate')
        z = z[..., :n]
        return z if logits else torch.softmax(z, dim=1)

    def annotate_batch_pre(self, batch: torch.Tensor, argdict: dict[str, Any]) -> torch.Tensor:
        batch = batch - batch.mean(axis=-1, keepdims=True)
        return batch / (batch.std(axis=-1, keepdims=True) + 1e-10)

    def annotate_batch_post(self, batch: torch.Tensor, piggyback: Any,
                            argdict: dict[str, Any]) -> torch.Tensor:
        batch = torch.transpose(batch, -1, -2)
        pre, post = argdict.get('blinding', self._annotate_args['blinding'][1])
        if pre > 0:
            batch[:, :pre] = np.nan
        if post > 0:
            batch[:, -post:] = np.nan
        return batch

    def classify_aggregate(self, annotations, argdict) -> sbu.ClassifyOutput:
        picks = self.picks_from_annotations(
            annotations.select(channel=f'{self.__class__.__name__}_P'),
            argdict.get('P_threshold', self._annotate_args['*_threshold'][1]), 'P')
        return sbu.ClassifyOutput(self.name, picks=sbu.PickList(sorted(picks)))

    def get_model_args(self):
        args = super().get_model_args()
        for key in ['citation', 'output_type', 'default_args', 'pred_sample', 'labels']:
            del args[key]
        args.update(in_samples=self.in_samples, n_fft=self.n_fft, hop=self.hop,
                    fmin=self.fmin, fmax=self.fmax, enc_filters=list(self.enc_filters),
                    unet_filters=list(self.unet_filters), kernel_size=self.kernel_size,
                    gru=self.gru_size, n_classes=self.n_classes, dropout=self.dropout)
        return args


def first_arrival_loss(logits, y):
    """Cross-entropy against the soft (P, noise[, earthquake]) labels, PhaseNet style."""
    return -(y * F.log_softmax(logits, dim=1)).sum(1).mean()


def eq_peak_loss(logits, mask):
    """-log(1 - max P) over each window's earthquake samples (mask (B, N) bool),
    averaged over the windows that have any.  The per-sample cross-entropy
    averages a 1 s false peak over 120 s, so it barely costs anything; this
    term charges for the single highest point, which is what becomes a pick."""
    has = mask.any(1)
    if not has.any():
        return logits.sum() * 0
    p = torch.softmax(logits[has], dim=1)[:, 0]
    peak = torch.where(mask[has], p, torch.zeros_like(p)).amax(1)
    return -torch.log1p(-peak.clamp(max=1 - 1e-6)).mean()
