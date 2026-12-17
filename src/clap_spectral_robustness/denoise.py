"""STFT denoisers: each one is a real gain applied to the noisy spectrum.

With Y the noisy STFT and N(k) the mean noise power measured on the reference, the
estimate is G(k, m) * Y(k, m): the noisy phase is kept. Both methods bound the gain
from below by sqrt(beta), so beta has the same meaning everywhere.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import istft, stft

STFT = dict(nperseg=1024, noverlap=768, window="hann")
EPS = 1e-20


@dataclass(frozen=True)
class SpectralSubtraction:
    """Power subtraction (Boll 1979) with over-subtraction and floor (Berouti et al. 1979)."""

    alpha: float
    beta: float

    def gain(self, snr_post):
        return np.sqrt(np.maximum(1 - self.alpha / snr_post, self.beta))


@dataclass(frozen=True)
class Wiener:
    """Wiener gain with the decision-directed a priori SNR (Ephraim & Malah 1984).

    eta = 0 uses the current frame only; eta close to 1 smooths the SNR over time,
    which is what removes the isolated peaks of musical noise.
    """

    eta: float
    beta: float

    def gain(self, snr_post):
        instantaneous = np.maximum(snr_post - 1, 0)
        floor = np.sqrt(self.beta)
        gains = np.empty_like(snr_post)
        previous = instantaneous[:, 0]
        for m in range(snr_post.shape[1]):
            snr_prio = self.eta * previous + (1 - self.eta) * instantaneous[:, m]
            gains[:, m] = np.maximum(snr_prio / (1 + snr_prio), floor)
            previous = gains[:, m] ** 2 * snr_post[:, m]
        return gains


def posterior_snr(noisy, reference):
    """Power of each noisy bin divided by the mean noise power of its frequency."""
    _, _, spectrum = stft(noisy, **STFT)
    _, _, noise = stft(reference, boundary=None, **STFT)
    profile = np.mean(np.abs(noise) ** 2, axis=1, keepdims=True)
    return np.maximum(np.abs(spectrum) ** 2, EPS) / np.maximum(profile, EPS)


def _filter(gain, audio):
    """Linear STFT filtering, without a signal-dependent peak normalisation."""
    _, _, spectrum = stft(audio, **STFT)
    _, filtered = istft(gain * spectrum, **STFT)
    return filtered[:len(audio)]


def _peak_scale(audio):
    return min(1.0, 0.99 / max(np.abs(audio).max(), EPS))


def apply_gain(gain, audio):
    filtered = _filter(gain, audio)
    return np.float32(filtered * _peak_scale(filtered))


def decompose_gain(gain, noisy, clean):
    """Return filtered signal and intact signal plus filtered residual noise.

    Use the *mixture's* output peak scale for both filtered components, matching
    apply_gain(gain, noisy). Thus signal + residual - clean equals the denoised
    mixture to numerical precision. Normalising either component separately
    breaks this identity. These artificial diagnostic signals are not clipped or
    independently normalised, even if a component exceeds the playback range.
    Only this diagnostic uses the known clean signal; the denoiser does not.
    """
    scale = _peak_scale(_filter(gain, noisy))
    signal = np.float32(scale * _filter(gain, clean))
    residual = np.float32(clean + scale * _filter(gain, noisy - clean))
    return signal, residual


def denoise(noisy, reference, method):
    return apply_gain(method.gain(posterior_snr(noisy, reference)), noisy)


def oracle_gain(noisy, clean):
    """Wiener gain from the true signal and noise spectra: what a perfect estimator would give."""
    _, _, signal = stft(clean, **STFT)
    _, _, noise = stft(noisy - clean, **STFT)
    signal_power, noise_power = np.abs(signal) ** 2, np.abs(noise) ** 2
    return signal_power / (signal_power + noise_power + EPS)
