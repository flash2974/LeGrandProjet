"""White and pink noise, mixed with a clip at a chosen SNR."""

from typing import NamedTuple

import numpy as np

REFERENCE_SAMPLES = 22_050  # 0.46 s at 48 kHz
PEAK = 0.99


class Mixture(NamedTuple):
    noisy: np.ndarray
    reference: np.ndarray  # noise-only excerpt, independent of the noise in `noisy`
    clean: np.ndarray  # the original, with the same anti-clipping gain as `noisy`


def white_noise(length, rng):
    noise = rng.standard_normal(length)
    return (noise - noise.mean()) / noise.std()


def pink_noise(length, rng):
    """Unit-variance noise with a 1/f power spectrum, shaped in the frequency domain."""
    spectrum = np.fft.rfft(rng.standard_normal(length))
    frequency = np.fft.rfftfreq(length)
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(frequency[1:])
    noise = np.fft.irfft(spectrum, n=length)
    return noise / noise.std()


GENERATORS = {"white": white_noise, "pink": pink_noise}


def clip_seed(seed, clip_id):
    """Each clip gets its own noise, shared by all SNRs and denoisers of a given seed."""
    return seed + 1000 * clip_id


def mix(clean, noise_type, snr_db, seed):
    """Add noise at `snr_db` relative to the mean power of the whole clip.

    The reference is an excerpt of a second realisation *as long as the clip*. Pink
    noise normalised over a short excerpt holds less low-frequency energy, so its
    remaining bands come out too loud: about 27 % too much power for 0.46 s against 5 s.
    """
    generate = GENERATORS[noise_type]
    noise_seed, reference_seed = np.random.SeedSequence(seed).spawn(2)
    noise = generate(len(clean), np.random.default_rng(noise_seed))
    reference = generate(len(clean), np.random.default_rng(reference_seed))[:REFERENCE_SAMPLES]

    clean = clean.astype(np.float64)
    level = np.sqrt(np.mean(clean**2) / 10 ** (snr_db / 10))
    noisy = clean + level * noise
    # One gain for all three signals prevents clipping and leaves the SNR unchanged.
    gain = min(1.0, PEAK / np.abs(noisy).max())
    return Mixture(*(np.float32(gain * x) for x in (noisy, level * reference, clean)))
