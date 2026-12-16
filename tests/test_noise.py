import numpy as np
import pytest
from scipy.signal import welch

from clap_spectral_robustness.metrics import snr_db
from clap_spectral_robustness.noise import GENERATORS, PEAK, mix, pink_noise

TONE = np.float32(0.5 * np.sin(2 * np.pi * 440 * np.arange(240_000) / 48_000))


def band_power(noise):
    """Mean density between 500 Hz and 20 kHz."""
    frequency, density = welch(noise, fs=48_000, nperseg=1024)
    return density[(frequency > 500) & (frequency < 20_000)].mean()


@pytest.mark.parametrize("noise_type", GENERATORS)
@pytest.mark.parametrize("target", [20, 10, 0])
def test_mixture_has_the_requested_snr_and_does_not_clip(noise_type, target):
    mixture = mix(TONE, noise_type, target, seed=1)
    assert snr_db(mixture.clean, mixture.noisy) == pytest.approx(target, abs=0.01)
    assert np.abs(mixture.noisy).max() <= PEAK + 1e-6


def test_pink_noise_slope_is_minus_one():
    frequency, density = welch(pink_noise(262_144, np.random.default_rng(0)), nperseg=2048)
    band = (frequency > 0.01) & (frequency < 0.4)
    slope = np.polyfit(np.log(frequency[band]), np.log(density[band]), 1)[0]
    assert slope == pytest.approx(-1, abs=0.1)


@pytest.mark.parametrize("noise_type", GENERATORS)
def test_reference_matches_the_added_noise_in_every_band(noise_type):
    """Regression: the pink reference used to be 27 % too loud because it was normalised alone."""
    ratios = []
    for seed in range(20):
        mixture = mix(TONE, noise_type, 0, seed)
        ratios.append(band_power(mixture.reference) / band_power(mixture.noisy - mixture.clean))
    assert np.mean(ratios) == pytest.approx(1, abs=0.04)


@pytest.mark.parametrize("noise_type", GENERATORS)
def test_reference_is_independent_of_the_added_noise(noise_type):
    mixture = mix(TONE, noise_type, 0, seed=3)
    added = (mixture.noisy - mixture.clean)[:len(mixture.reference)]
    assert abs(np.corrcoef(np.diff(added), np.diff(mixture.reference))[0, 1]) < 0.05


def test_same_seed_same_mixture():
    for first, second in zip(mix(TONE, "pink", 10, seed=5), mix(TONE, "pink", 10, seed=5)):
        np.testing.assert_array_equal(first, second)
