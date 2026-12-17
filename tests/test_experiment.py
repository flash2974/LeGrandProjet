import numpy as np
import pytest
from types import SimpleNamespace

from clap_spectral_robustness import experiment
from clap_spectral_robustness.denoise import SpectralSubtraction
from clap_spectral_robustness.esc50 import Clip
from clap_spectral_robustness.protocol import CLASSIC, CONDITIONS, DEV_SEED, TEST_SEEDS

CLIP = Clip(id=3, filename="tone.wav", target=0, source=0)
TUNED = dict(subtraction=dict(alpha=0.5, beta=0.6), wiener=dict(eta=0.5, beta=0.4))
SELECTED = TUNED | {f"{name}_per_condition": {f"{noise}_{snr}": settings for noise, snr in CONDITIONS}
                    for name, settings in TUNED.items()}


@pytest.fixture(autouse=True)
def waveforms_instead_of_log_mels(monkeypatch):
    """Let the tests look at the audio itself, on a quiet tone that never clips."""
    tone = np.float32(0.05 * np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000))
    monkeypatch.setattr(experiment, "load_audio", lambda root, filename: tone)
    monkeypatch.setattr(experiment, "log_mel", np.stack)


def test_signal_and_residual_parts_add_up_to_the_denoised_clip():
    rows, audios = experiment.clip_versions(CLIP, [1], experiment.methods_from(SELECTED), diagnostics=True)
    original = audios[0]
    for noise, snr in CONDITIONS:
        version = {row["method"]: audio for row, audio in zip(rows, audios)
                   if (row.get("noise"), row.get("snr")) == (noise, snr)}
        for name in CLASSIC:
            recomposed = version[f"{name}_signal"] + version[f"{name}_residual"] - original
            np.testing.assert_allclose(recomposed, version[name], atol=1e-5)


def test_seeds_change_the_noise_and_nothing_else():
    methods = dict.fromkeys(CONDITIONS, {"subtraction": SpectralSubtraction(1, 0.05)})
    _, first = experiment.clip_versions(CLIP, [1], methods, diagnostics=False)
    _, again = experiment.clip_versions(CLIP, [1], methods, diagnostics=False)
    _, other = experiment.clip_versions(CLIP, [2], methods, diagnostics=False)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first[0], other[0])
    assert not np.allclose(first[1], other[1])


def test_tuning_noise_is_never_reused_for_testing():
    assert DEV_SEED not in TEST_SEEDS
    assert max(*TEST_SEEDS, DEV_SEED) - min(*TEST_SEEDS, DEV_SEED) < 1000  # otherwise clip seeds could collide


def test_decomposition_keeps_a_shared_scale_when_a_component_exceeds_the_peak(monkeypatch):
    """A low-pass filter can overshoot on one component despite an attenuating gain.

    Partial cancellation keeps the mixture quiet, while the filtered clean square
    wave exceeds 0.99. Normalising the components separately breaks additivity.
    """
    clean = np.float32(0.9 * np.sign(np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000)))
    noisy = np.float32(0.5 * clean)
    gain = np.zeros((513, 1), dtype=np.float32)
    gain[:20] = 1.0
    method = SimpleNamespace(gain=lambda _: gain)
    methods = dict.fromkeys(CONDITIONS, {name: method for name in CLASSIC})
    monkeypatch.setattr(experiment, "load_audio", lambda *_: clean)
    monkeypatch.setattr(experiment, "mix", lambda *_: (noisy, np.ones(2048, dtype=np.float32), clean))

    rows, audios = experiment.clip_versions(CLIP, [1], methods, diagnostics=True)
    for noise, snr in CONDITIONS:
        version = {row["method"]: audio for row, audio in zip(rows, audios)
                   if (row.get("noise"), row.get("snr")) == (noise, snr)}
        for name in CLASSIC:
            assert np.abs(version[f"{name}_signal"]).max() > 0.99
            np.testing.assert_allclose(
                version[f"{name}_signal"] + version[f"{name}_residual"] - clean,
                version[name], atol=1e-5,
            )
