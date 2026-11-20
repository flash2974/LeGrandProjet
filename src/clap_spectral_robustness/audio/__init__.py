"""Audio processing utilities: noise addition, spectral subtraction, and quality metrics."""

from .noise import generate_white_noise, generate_pink_noise, add_noise, compute_signal_power
from .spectral_sub import SpectralSubtractor
from .metrics import compute_snr, compute_segmental_snr, evaluate_audio_quality

__all__ = [
    "generate_white_noise",
    "generate_pink_noise",
    "add_noise",
    "compute_signal_power",
    "SpectralSubtractor",
    "compute_snr",
    "compute_segmental_snr",
    "evaluate_audio_quality",
]
