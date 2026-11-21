"""Unit tests for CLAP Zero-Shot Classifier."""

import numpy as np
import pytest
import torch
from clap_spectral_robustness.model.clap_classifier import ClapZeroShotClassifier


def test_clap_classifier_initialization_and_prediction():
    classes = ["dog", "rain", "clock_alarm"]
    clf = ClapZeroShotClassifier(class_names=classes)

    assert clf.text_embeddings is not None
    assert clf.text_embeddings.shape[0] == 3
    assert clf.text_embeddings.shape[1] == 512

    # Test dummy 48 kHz audio input (1 second)
    dummy_audio = np.zeros(48000, dtype=np.float32)
    preds, probs = clf.predict([dummy_audio, dummy_audio])

    assert len(preds) == 2
    assert probs.shape == (2, 3)
    assert np.all(preds >= 0) and np.all(preds < 3)
    # Check that probabilities sum to ~1
    assert np.allclose(np.sum(probs, axis=-1), 1.0, atol=1e-5)
