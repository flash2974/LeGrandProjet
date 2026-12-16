import numpy as np
import pytest

from clap_spectral_robustness.clap import ZeroShotClassifier, log_mel


@pytest.fixture(scope="module")
def classifier():
    return ZeroShotClassifier(batch_size=2)


def test_embeddings_are_unit_vectors_whatever_the_batch(classifier):
    noise = np.float32(0.1 * np.random.default_rng(0).standard_normal((3, 240_000)))
    features = log_mel(list(noise))
    together = classifier.embed(features).cpu().numpy()
    np.testing.assert_allclose(np.linalg.norm(together, axis=1), 1, atol=1e-4)
    np.testing.assert_allclose(classifier.embed(features[2:]).cpu().numpy()[0], together[2], atol=5e-3)


def test_white_noise_sounds_like_a_vacuum_cleaner(classifier):
    noise = np.float32(0.1 * np.random.default_rng(0).standard_normal(240_000))
    prediction, confidence = classifier.classify(classifier.embed(log_mel([noise])))
    assert prediction[0] == 36 and 0 < confidence[0] <= 1
