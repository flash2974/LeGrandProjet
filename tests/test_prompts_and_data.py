"""Unit tests for ESC-50 taxonomy, classes, and prompt templates."""

from clap_spectral_robustness.data.prompts import (
    ESC50_CLASSES,
    TAXONOMY,
    CLASS_TO_CATEGORY,
    get_prompts_for_classes,
    clean_label,
)


def test_esc50_classes_and_taxonomy():
    assert len(ESC50_CLASSES) == 50
    assert len(TAXONOMY) == 5
    total_tax_classes = sum(len(c) for c in TAXONOMY.values())
    assert total_tax_classes == 50

    for c in ESC50_CLASSES:
        assert c in CLASS_TO_CATEGORY


def test_prompts_generation():
    prompts = get_prompts_for_classes(["dog", "sea_waves", "car_horn"])
    assert len(prompts) == 3
    assert prompts[0] == "this is the sound of dog"
    assert prompts[1] == "this is the sound of sea waves"
    assert prompts[2] == "this is the sound of car horn"
