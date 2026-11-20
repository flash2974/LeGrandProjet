"""Unit tests for noise generation and calibrated SNR noise addition."""

import numpy as np
import pytest
from clap_spectral_robustness.audio.noise import (
    generate_white_noise,
    generate_pink_noise,
    add_noise,
)
from clap_spectral_robustness.audio.metrics import compute_snr


def test_white_noise_properties():
    length = 48000
    noise = generate_white_noise(length, rng=np.random.default_rng(42))
    assert len(noise) == length
    assert np.isclose(np.mean(noise), 0.0, atol=0.05)
    assert np.isclose(np.std(noise), 1.0, atol=0.05)


def test_pink_noise_properties():
    length = 48000
    noise = generate_pink_noise(length, rng=np.random.default_rng(42))
    assert len(noise) == length
    assert np.isclose(np.mean(noise), 0.0, atol=0.05)
    assert np.isclose(np.std(noise), 1.0, atol=0.05)


@pytest.mark.parametrize("target_snr", [20.0, 10.0, 0.0])
@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_add_noise_snr_calibration(target_snr, noise_type):
    # Create synthetic test signal (440 Hz sine wave)
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    clean = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    noisy, noise_ref, clean_scaled = add_noise(
        clean_signal=clean,
        noise_type=noise_type,
        snr_db=target_snr,
        seed=123,
        noise_ref_duration_samples=sr // 2,
    )

    assert len(noisy) == len(clean)
    assert len(noise_ref) == sr // 2
    assert not np.isnan(noisy).any()
    assert np.max(np.abs(noisy)) <= 1.0

    # Verify that measured SNR with clean_scaled matches target SNR accurately
    measured_snr = compute_snr(clean_scaled, noisy)
    assert np.isclose(measured_snr, target_snr, atol=0.5), f"Expected ~{target_snr} dB, got {measured_snr:.2f} dB"

    # Verify that noise reference has matching power spectrum level
    var_added = np.var(noisy - clean_scaled)
    var_ref = np.var(noise_ref)
    assert np.isclose(var_added, var_ref, rtol=0.25)
