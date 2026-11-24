"""Exercise official folds, balanced selection and real WAV decoding offline."""

import csv
import numpy as np
import pytest
import soundfile as sf

from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.data.prompts import ESC50_CLASSES


@pytest.fixture
def esc50_fixture(tmp_path):
    (tmp_path / 'meta').mkdir()
    (tmp_path / 'audio').mkdir()
    rows = []
    t = np.arange(2205) / 22050
    waveform = .2 * np.sin(2 * np.pi * 440 * t)
    for fold in [1, 2]:
        for target, category in enumerate(ESC50_CLASSES):
            for take in ['A', 'B']:
                filename = f'{fold}-{target}-{take}-{target}.wav'
                sf.write(tmp_path / 'audio' / filename, waveform, 22050)
                rows.append(dict(filename=filename, fold=fold, target=target, category=category))
    with (tmp_path / 'meta/esc50.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


def test_folds_are_disjoint_and_selection_balanced(esc50_fixture):
    dev = ESC50Dataset(esc50_fixture, folds=[1], samples_per_class=1, seed=12)
    test = ESC50Dataset(esc50_fixture, folds=[2], samples_per_class=1, seed=12)
    repeat = ESC50Dataset(esc50_fixture, folds=[1], samples_per_class=1, seed=12)
    assert len(dev) == len(test) == 50
    assert sorted(row['target'] for row in dev.metadata) == list(range(50))
    assert dev.metadata == repeat.metadata
    assert not {r['filename'] for r in dev.metadata} & {r['filename'] for r in test.metadata}


def test_audio_resampling_and_metadata(esc50_fixture):
    dataset = ESC50Dataset(esc50_fixture, folds=[1])
    audio, target, category, meta = dataset[0]
    assert len(audio) == 4800
    assert audio.dtype == np.float32 and np.isfinite(audio).all()
    assert ESC50_CLASSES[target] == category
    assert meta['fold'] == 1 and meta['taxonomy'] == 'Animals'


def test_rejects_unbalanced_request(esc50_fixture):
    with pytest.raises(ValueError, match='insufficient samples'):
        ESC50Dataset(esc50_fixture, folds=[1], samples_per_class=3)
