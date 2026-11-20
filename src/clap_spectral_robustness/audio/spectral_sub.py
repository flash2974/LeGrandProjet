"""Spectral Subtraction denoising module based on Boll (1979) and Berouti et al. (1979).

Implements STFT-based magnitude and power spectral subtraction with an over-subtraction
factor (alpha) and spectral floor (beta) to suppress musical noise. Noise estimation is
computed strictly from an external stationary noise reference segment without peeking
into the clean signal.
"""

from typing import Optional, Literal
import numpy as np
from scipy import signal as sp_signal


class SpectralSubtractor:
    """Spectral Subtraction filter using STFT and iSTFT.

    Args:
        n_fft: FFT window size (default: 1024).
        hop_length: Hop length between successive frames (default: 256 for 75% overlap).
        window: Window type, e.g. 'hann' or 'hamming' (default: 'hann').
        alpha: Over-subtraction factor (>= 1.0). Higher values remove more noise
               at the risk of speech/signal distortion.
        beta: Spectral floor factor (0.001 to 0.1). Prevents spectral nulls that
              manifest as disturbing 'musical noise'.
        subtraction_domain: 'power' (gamma=2) or 'magnitude' (gamma=1).
    """

    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        window: str = "hann",
        alpha: float = 1.5,
        beta: float = 0.02,
        subtraction_domain: Literal["power", "magnitude"] = "power",
    ):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = window
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.subtraction_domain = subtraction_domain
        self.gamma = 2.0 if subtraction_domain == "power" else 1.0

    def estimate_noise_profile(self, noise_ref: np.ndarray) -> np.ndarray:
        """Estimate the stationary noise spectral profile from a pure noise reference segment.

        Args:
            noise_ref: 1D array of noise reference audio samples.

        Returns:
            1D array of average spectral density across frequency bins of shape (n_fft // 2 + 1,).
        """
        _, _, Z_noise = sp_signal.stft(
            noise_ref,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            window=self.window,
            boundary=None,
            padded=True,
        )

        # Spectral magnitude or power
        noise_spec = np.abs(Z_noise) ** self.gamma
        # Average across all time frames in reference segment
        noise_profile = np.mean(noise_spec, axis=1)
        return noise_profile

    def denoise(
        self,
        noisy_signal: np.ndarray,
        noise_ref: np.ndarray,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> np.ndarray:
        """Apply spectral subtraction to denoise the input signal.

        Args:
            noisy_signal: 1D array of noisy audio samples.
            noise_ref: 1D array of stationary noise reference samples.
            alpha: Optional override for over-subtraction factor.
            beta: Optional override for spectral floor factor.

        Returns:
            denoised_signal: Denoised 1D audio array of same length as noisy_signal.
        """
        a = self.alpha if alpha is None else float(alpha)
        b = self.beta if beta is None else float(beta)

        # 1. Estimate noise spectral profile from external noise reference
        noise_profile = self.estimate_noise_profile(noise_ref)  # shape: (n_bins,)

        # 2. Compute STFT of noisy signal
        original_length = len(noisy_signal)
        _, _, Z_noisy = sp_signal.stft(
            noisy_signal,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            window=self.window,
            boundary="zeros",
            padded=True,
        )

        magnitude = np.abs(Z_noisy)
        phase = np.angle(Z_noisy)

        noisy_spec = magnitude ** self.gamma

        # 3. Apply generalized subtraction with spectral floor (Berouti et al.)
        # Expand noise profile across all time frames: shape (n_bins, 1)
        noise_expanded = noise_profile[:, np.newaxis]

        # Subtracted spectrum: Y^gamma - alpha * N^gamma
        subtracted = noisy_spec - a * noise_expanded

        # Spectral floor: beta * Y^gamma
        spectral_floor = b * noisy_spec

        # Clean spectrum estimation
        clean_spec = np.maximum(subtracted, spectral_floor)

        # Convert back to linear amplitude magnitude
        clean_magnitude = clean_spec ** (1.0 / self.gamma)

        # 4. Reconstruct complex STFT with original phase
        Z_clean = clean_magnitude * np.exp(1j * phase)

        # 5. Inverse STFT to return to time domain
        _, denoised_raw = sp_signal.istft(
            Z_clean,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            window=self.window,
            boundary=True,
        )

        # Match exact length
        if len(denoised_raw) >= original_length:
            denoised_signal = denoised_raw[:original_length]
        else:
            denoised_signal = np.pad(denoised_raw, (0, original_length - len(denoised_raw)))

        # Safeguard normalization against potential clipping
        peak = np.max(np.abs(denoised_signal))
        if peak > 1.0:
            denoised_signal = denoised_signal / peak * 0.99

        return denoised_signal.astype(np.float32)
