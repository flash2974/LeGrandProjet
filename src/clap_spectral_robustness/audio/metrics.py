"""Audio quality and distortion evaluation metrics.

Provides Signal-to-Noise Ratio (SNR) and Segmental SNR (SegSNR) to quantify
noise corruption and restoration quality according to signal processing standards.
"""

from typing import Dict
import numpy as np


def compute_snr(clean: np.ndarray, degraded: np.ndarray, eps: float = 1e-10) -> float:
    """Calculate the global Signal-to-Noise Ratio (SNR) in decibels.

    Args:
        clean: 1D array of original ground truth audio.
        degraded: 1D array of degraded/restored audio.
        eps: Small epsilon to avoid division by zero.

    Returns:
        SNR value in dB.
    """
    min_len = min(len(clean), len(degraded))
    c = clean[:min_len].astype(np.float64)
    d = degraded[:min_len].astype(np.float64)

    noise_error = c - d
    signal_power = np.sum(c ** 2)
    noise_power = np.sum(noise_error ** 2)

    if noise_power < eps:
        return 100.0  # Identical or nearly identical signals

    snr_val = 10.0 * np.log10((signal_power + eps) / (noise_power + eps))
    return float(snr_val)


def compute_segmental_snr(
    clean: np.ndarray,
    degraded: np.ndarray,
    frame_len: int = 1024,
    hop_len: int = 512,
    lower_threshold_db: float = -10.0,
    upper_threshold_db: float = 35.0,
    eps: float = 1e-10,
) -> float:
    """Compute Segmental SNR (SegSNR) in dB with threshold clamping.

    Clamping avoids silent frames having excessive negative influence on the metric.

    Args:
        clean: 1D array of clean signal.
        degraded: 1D array of degraded or restored signal.
        frame_len: Length of segment in samples.
        hop_len: Hop length in samples.
        lower_threshold_db: Minimum clamped SNR per frame.
        upper_threshold_db: Maximum clamped SNR per frame.
        eps: Numerical stability constant.

    Returns:
        Average segmental SNR in dB.
    """
    min_len = min(len(clean), len(degraded))
    c = clean[:min_len].astype(np.float64)
    d = degraded[:min_len].astype(np.float64)

    num_frames = (min_len - frame_len) // hop_len + 1
    if num_frames <= 0:
        return compute_snr(clean, degraded, eps=eps)

    frame_snrs = []
    for i in range(num_frames):
        start = i * hop_len
        end = start + frame_len
        c_frame = c[start:end]
        d_frame = d[start:end]

        sig_p = np.sum(c_frame ** 2)
        err_p = np.sum((c_frame - d_frame) ** 2)

        if sig_p < 1e-6:
            # Skip silent/quiescent clean frames
            continue

        snr = 10.0 * np.log10((sig_p + eps) / (err_p + eps))
        snr_clamped = np.clip(snr, lower_threshold_db, upper_threshold_db)
        frame_snrs.append(snr_clamped)

    if not frame_snrs:
        return compute_snr(clean, degraded, eps=eps)

    return float(np.mean(frame_snrs))


def evaluate_audio_quality(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
) -> Dict[str, float]:
    """Compute comprehensive reconstruction quality comparison metrics.

    Args:
        clean: Ground truth audio.
        noisy: Audio with additive noise.
        denoised: Audio after spectral subtraction.

    Returns:
        Dictionary containing SNR and SegSNR before and after denoising and their delta.
    """
    snr_in = compute_snr(clean, noisy)
    snr_out = compute_snr(clean, denoised)
    segsnr_in = compute_segmental_snr(clean, noisy)
    segsnr_out = compute_segmental_snr(clean, denoised)

    return {
        "snr_noisy": snr_in,
        "snr_denoised": snr_out,
        "delta_snr": snr_out - snr_in,
        "segsnr_noisy": segsnr_in,
        "segsnr_denoised": segsnr_out,
        "delta_segsnr": segsnr_out - segsnr_in,
    }
