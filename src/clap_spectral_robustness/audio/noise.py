"""Noise generation and addition module for audio robustness experiments.

Supports White Noise and Pink Noise (1/f) calibrated at targeted SNR levels (dB).
Provides separate, stationary noise reference segments for spectral estimation
as specified in the experimental protocol.
"""

from typing import Tuple, Optional
import numpy as np


def generate_white_noise(length: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Generate normalized zero-mean unit-variance white Gaussian noise.

    Args:
        length: Number of audio samples to generate.
        rng: Optional NumPy random Generator for reproducibility.

    Returns:
        1D NumPy array of shape (length,) with unit variance.
    """
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.standard_normal(size=length).astype(np.float32)
    std = np.std(noise)
    if std > 1e-8:
        noise = (noise - np.mean(noise)) / std
    return noise


def generate_pink_noise(length: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Generate normalized pink noise (1/f power spectral density) via frequency filtering.

    Args:
        length: Number of audio samples to generate.
        rng: Optional NumPy random Generator for reproducibility.

    Returns:
        1D NumPy array of shape (length,) with unit variance.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Generate white noise in frequency domain
    white = rng.standard_normal(size=length).astype(np.float64)
    fft_vals = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length)

    # 1 / sqrt(f) filter for pink noise amplitude spectrum (1/f power spectrum)
    freqs[0] = freqs[1] if len(freqs) > 1 else 1.0  # Avoid division by zero at DC
    pink_filter = 1.0 / np.sqrt(freqs)
    pink_filter[0] = 0.0  # Zero DC component

    pink_fft = fft_vals * pink_filter
    pink = np.fft.irfft(pink_fft, n=length).astype(np.float32)

    # Normalize to zero-mean and unit variance
    std = np.std(pink)
    if std > 1e-8:
        pink = (pink - np.mean(pink)) / std
    return pink


def compute_signal_power(signal: np.ndarray) -> float:
    """Compute the average power (mean square amplitude) of a signal."""
    return float(np.mean(signal.astype(np.float64) ** 2))


def add_noise(
    clean_signal: np.ndarray,
    noise_type: str,
    snr_db: float,
    seed: Optional[int] = None,
    noise_ref_duration_samples: int = 22050,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add additive stationary noise to a clean audio signal at a specific SNR (dB).

    Also generates an independent reference segment of the same stationary noise
    for the spectral subtraction noise estimator, matching the exact proposal requirement.
    Scales the mixture and clean reference consistently to prevent clipping while maintaining exact SNR.

    Args:
        clean_signal: 1D array of clean audio samples (float32).
        noise_type: 'white' or 'pink'.
        snr_db: Target Signal-to-Noise Ratio in decibels (e.g., 20.0, 10.0, 0.0).
        seed: Random seed for reproducibility.
        noise_ref_duration_samples: Length of the pure noise reference segment (e.g. 1 sec at 22050 Hz).

    Returns:
        noisy_signal: Signal with added noise, guaranteed in [-1, 1] without clipping.
        noise_only_ref: Independent segment of the same noise process for profile estimation.
        clean_signal_scaled: Ground truth clean signal with matching headroom scaling.
    """
    noise_seed, reference_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(noise_seed)
    reference_rng = np.random.default_rng(reference_seed)
    signal_len = len(clean_signal)

    # Generate full noise realization
    if noise_type.lower() == "white":
        additive_noise_raw = generate_white_noise(signal_len, rng=rng)
        noise_ref_raw = generate_white_noise(noise_ref_duration_samples, rng=reference_rng)
    elif noise_type.lower() == "pink":
        additive_noise_raw = generate_pink_noise(signal_len, rng=rng)
        noise_ref_raw = generate_pink_noise(noise_ref_duration_samples, rng=reference_rng)
    else:
        raise ValueError(f"Unknown noise type: '{noise_type}'. Expected 'white' or 'pink'.")

    # Independent streams prevent the pink reference sharing a filtered realization.

    # Calculate required noise power for targeted SNR
    clean_float = clean_signal.astype(np.float32)
    sig_power = compute_signal_power(clean_float)
    if sig_power < 1e-12:
        target_noise_power = 1e-6
    else:
        target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))

    current_noise_power = compute_signal_power(additive_noise_raw)
    scale = np.sqrt(target_noise_power / (current_noise_power + 1e-12))

    scaled_noise = (additive_noise_raw * scale).astype(np.float32)
    scaled_noise_ref = (noise_ref_raw * scale).astype(np.float32)

    unscaled_mixture = clean_float + scaled_noise

    # Headroom handling: scale both clean and noise equally to avoid clipping while preserving exact SNR
    peak = np.max(np.abs(unscaled_mixture))
    if peak > 0.99:
        norm_factor = 0.99 / peak
        clean_signal_scaled = clean_float * norm_factor
        scaled_noise = scaled_noise * norm_factor
        scaled_noise_ref = scaled_noise_ref * norm_factor
        noisy_signal = clean_signal_scaled + scaled_noise
    else:
        clean_signal_scaled = clean_float
        noisy_signal = unscaled_mixture

    return noisy_signal, scaled_noise_ref, clean_signal_scaled
