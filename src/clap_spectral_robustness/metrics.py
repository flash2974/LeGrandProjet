"""Reconstruction quality, always measured against the original clip."""

import numpy as np

EPS = 1e-10


def snr_db(clean, estimate):
    clean, estimate = np.float64(clean), np.float64(estimate)
    return 10 * np.log10((np.sum(clean**2) + EPS) / (np.sum((clean - estimate) ** 2) + EPS))


def log_mel_distance_db(clean_features, features):
    """RMS difference between two CLAP inputs, which are log-mel spectrograms in dB."""
    return float(np.sqrt(np.mean((clean_features - features) ** 2)))
