import numpy as np
import pandas as pd
import pytest

from clap_spectral_robustness.analysis import holm, paired_difference


def test_takes_of_one_recording_count_once():
    """Twenty clips but two recordings with opposite effects: nothing can be concluded."""
    first = pd.Series([1.0] * 10 + [0.0] * 10)
    sources = pd.Series([0] * 10 + [1] * 10)
    result = paired_difference(first, 1 - first, sources, np.random.default_rng(0))
    assert (result["delta"], result["low"], result["high"]) == (0, -100, 100)
    assert result["p"] == 1


def test_identical_predictions_give_no_difference():
    scores = pd.Series([1.0, 0.0, 1.0])
    result = paired_difference(scores, scores, pd.Series([0, 1, 2]), np.random.default_rng(0))
    assert result == dict(delta=0, low=0, high=0, p=1)


def test_clear_effect_is_detected():
    rng = np.random.default_rng(0)
    second = pd.Series(rng.random(400) < 0.5, dtype=float)
    first = pd.Series(np.where(rng.random(400) < 0.3, 1.0, second))
    result = paired_difference(first, second, pd.Series(range(400)), rng)
    assert result["low"] > 0 and result["p"] < 0.001


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
