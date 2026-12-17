import numpy as np
import pytest
from scipy.signal import istft, stft

from clap_spectral_robustness.denoise import (STFT, SpectralSubtraction, Wiener, apply_gain, decompose_gain,
                                              denoise, oracle_gain, posterior_snr)
from clap_spectral_robustness.metrics import snr_db
from clap_spectral_robustness.noise import mix

TIME = np.arange(96_000) / 48_000
CHORD = np.float32(0.4 * np.sin(2 * np.pi * 440 * TIME) + 0.3 * np.sin(2 * np.pi * 880 * TIME))
METHODS = [SpectralSubtraction(1.0, 0.05), Wiener(0.0, 0.05), Wiener(0.98, 0.05)]


@pytest.mark.parametrize("method", METHODS, ids=repr)
@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_denoising_a_chord_improves_its_snr(method, noise_type):
    noisy, reference, clean = mix(CHORD, noise_type, 5, seed=0)
    denoised = denoise(noisy, reference, method)
    assert denoised.shape == noisy.shape
    assert snr_db(clean, denoised) > snr_db(clean, noisy) + 2


@pytest.mark.parametrize("method", METHODS, ids=repr)
def test_gain_stays_between_the_floor_and_one(method):
    noisy, reference, _ = mix(CHORD, "white", 0, seed=0)
    gain = method.gain(posterior_snr(noisy, reference))
    assert gain.min() == pytest.approx(np.sqrt(method.beta))
    assert gain.max() <= 1


def test_subtraction_on_hand_computed_bins():
    # Noisy power 10 and noise power 4 leave 6/10; below the noise level the floor applies.
    gain = SpectralSubtraction(alpha=1, beta=0.05).gain(np.array([[10 / 4, 0.5]]))
    np.testing.assert_allclose(gain**2, [[0.6, 0.05]])


def test_wiener_without_smoothing_is_the_squared_subtraction_gain():
    snr_post = np.random.default_rng(0).exponential(3, size=(5, 50))
    subtraction = SpectralSubtraction(alpha=1, beta=0).gain(snr_post)
    np.testing.assert_allclose(Wiener(eta=0, beta=0).gain(snr_post), subtraction**2, atol=1e-12)


def test_smoothing_makes_the_gain_steadier_on_pure_noise():
    snr_post = np.random.default_rng(0).exponential(1, size=(100, 400))
    assert Wiener(0.98, 0.01).gain(snr_post).std() < 0.5 * Wiener(0.0, 0.01).gain(snr_post).std()


def test_unit_gain_returns_the_input():
    noisy, *_ = mix(CHORD, "white", 10, seed=0)
    np.testing.assert_allclose(apply_gain(1.0, noisy), noisy, atol=1e-5)


def test_oracle_beats_the_estimators():
    noisy, reference, clean = mix(CHORD, "white", 0, seed=0)
    best = max(snr_db(clean, denoise(noisy, reference, method)) for method in METHODS)
    assert snr_db(clean, apply_gain(oracle_gain(noisy, clean), noisy)) > best


@pytest.mark.parametrize("level", [0.2, 1.0])
def test_main_filter_output_is_unchanged_by_the_decomposition_fix(level):
    """Compare with the pre-fix implementation, including active peak scaling."""
    audio = np.float32(level * np.sign(np.sin(2 * np.pi * 440 * TIME)))
    gain = np.zeros((513, 1), dtype=np.float32)
    gain[:20] = 1.0
    _, _, spectrum = stft(audio, **STFT)
    _, raw = istft(gain * spectrum, **STFT)
    raw = raw[:len(audio)]
    scale = min(1.0, 0.99 / max(np.abs(raw).max(), 1e-20))
    assert (scale < 1.0) == (level == 1.0)
    expected = np.float32(raw * scale)
    np.testing.assert_array_equal(apply_gain(gain, audio), expected)


def test_decomposition_uses_the_mixture_scale_when_its_peak_limit_is_active():
    noisy = np.float32(np.sign(np.sin(2 * np.pi * 440 * TIME)))
    clean = np.float32(0.5 * noisy)
    gain = np.zeros((513, 1), dtype=np.float32)
    gain[:20] = 1.0
    signal, residual = decompose_gain(gain, noisy, clean)
    denoised = apply_gain(gain, noisy)
    np.testing.assert_allclose(signal, 0.5 * denoised, atol=1e-6)
    np.testing.assert_allclose(signal + residual - clean, denoised, atol=1e-6)
