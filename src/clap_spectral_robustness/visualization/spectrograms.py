"""Spectrogram and waveform comparison generator.

Visualizes Clean vs. Noisy vs. Denoised signals in time and frequency domains
to inspect noise floor attenuation, harmonic preservation, and spectral artifacts (musical noise).
"""

from pathlib import Path
from typing import Optional, Union
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal


def plot_triplet_spectrograms(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    sr: int = 48000,
    title_prefix: str = "Audio Comparison",
    noise_label: str = "White Noise @ 10 dB",
    save_path: Optional[Union[str, Path]] = None,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> plt.Figure:
    """Generate a high-resolution 3-row comparison figure with waveforms and spectrograms.

    Args:
        clean: 1D array of original clean signal.
        noisy: 1D array of noisy signal.
        denoised: 1D array of denoised signal after spectral subtraction.
        sr: Audio sample rate in Hz.
        title_prefix: Class or clip name for the figure title.
        noise_label: Label describing noise condition (e.g. 'Pink Noise @ 0 dB').
        save_path: Optional file path to save image.
        n_fft: FFT window size for spectrogram.
        hop_length: Hop length between frames.

    Returns:
        Matplotlib Figure object.
    """
    signals = [
        ("Clean Audio (Ground Truth)", clean),
        (f"Noisy Audio ({noise_label})", noisy),
        ("Denoised Audio (Spectral Subtraction)", denoised),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 8), dpi=300, gridspec_kw={"width_ratios": [1, 2]})

    # Calculate global max/min dB for consistent color scaling
    db_specs = []
    times_list = []
    freqs_list = []

    for _, sig in signals:
        f, t, Sxx = sp_signal.spectrogram(
            sig,
            fs=sr,
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
            window="hann",
            scaling="spectrum",
        )
        # Convert to dB relative to peak
        spec_db = 10.0 * np.log10(np.maximum(Sxx, 1e-10))
        db_specs.append(spec_db)
        freqs_list.append(f)
        times_list.append(t)

    vmin = max(np.percentile(db_specs[0], 5), -80.0)
    vmax = np.max([np.max(s) for s in db_specs])

    for i, (label, sig) in enumerate(signals):
        # 1. Waveform plot
        ax_wave = axes[i, 0]
        time_axis = np.arange(len(sig)) / sr
        ax_wave.plot(time_axis, sig, color="#2c3e50", linewidth=0.7)
        ax_wave.set_ylabel("Amplitude", fontsize=9)
        ax_wave.set_ylim(-1.05, 1.05)
        ax_wave.set_title(label, fontsize=10, fontweight="bold", loc="left")
        ax_wave.grid(True, linestyle="--", alpha=0.3)
        if i == 2:
            ax_wave.set_xlabel("Time (seconds)", fontsize=9)
        else:
            ax_wave.set_xticklabels([])

        # 2. Spectrogram plot
        ax_spec = axes[i, 1]
        im = ax_spec.pcolormesh(
            times_list[i],
            freqs_list[i] / 1000.0,  # kHz
            db_specs[i],
            shading="gouraud",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax_spec.set_ylabel("Freq (kHz)", fontsize=9)
        ax_spec.set_ylim(0, min(sr / 2000.0, 20.0))  # Up to 20 kHz
        if i == 2:
            ax_spec.set_xlabel("Time (seconds)", fontsize=9)
        else:
            ax_spec.set_xticklabels([])

    # Shared colorbar for spectrograms
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Power Spectral Density (dB)", fontsize=9)

    fig.suptitle(f"{title_prefix} - Signal & Spectral Analysis", fontsize=13, fontweight="bold", y=0.98)
    plt.subplots_adjust(right=0.90, hspace=0.35, wspace=0.15)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")

    return fig
