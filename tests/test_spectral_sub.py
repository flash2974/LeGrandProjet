"""Unit tests for Spectral Subtraction algorithm."""

import numpy as np
import pytest
from clap_spectral_robustness.audio.noise import add_noise
from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.audio.metrics import compute_snr


def test_spectral_subtraction_gain_on_harmonic_signal():
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Harmonic audio signal: 440 Hz + 880 Hz
    clean = (0.4 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)

    noisy, noise_ref, clean_scaled = add_noise(clean, noise_type="white", snr_db=5.0, seed=42)
    in_snr = compute_snr(clean_scaled, noisy)

    subtractor = SpectralSubtractor(n_fft=1024, hop_length=256, alpha=1.5, beta=0.02, subtraction_domain="power")
    denoised = subtractor.denoise(noisy, noise_ref)

    assert len(denoised) == len(clean)
    assert not np.isnan(denoised).any()
    assert np.max(np.abs(denoised)) <= 1.0

    out_snr = compute_snr(clean_scaled, denoised)
    snr_gain = out_snr - in_snr

    # Spectral subtraction should measurably improve SNR on stationary noise
    assert snr_gain > 2.0, f"Expected SNR gain > 2.0 dB, got {snr_gain:.2f} dB"


@pytest.mark.parametrize("domain", ["power", "magnitude"])
def test_spectral_subtraction_domains(domain):
    sr = 48000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    clean = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

    noisy, noise_ref, clean_scaled = add_noise(clean, noise_type="pink", snr_db=10.0, seed=99)
    subtractor = SpectralSubtractor(n_fft=1024, hop_length=256, alpha=2.0, beta=0.01, subtraction_domain=domain)
    denoised = subtractor.denoise(noisy, noise_ref)

    assert len(denoised) == len(clean)
    assert not np.isnan(denoised).any()
