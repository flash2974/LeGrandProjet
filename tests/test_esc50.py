import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from clap_spectral_robustness.esc50 import CLASSES, load_audio, load_clips


@pytest.fixture
def root(tmp_path):
    """Two folds, four takes per class, all cut from the same 0.1 s tone at 44.1 kHz."""
    (tmp_path / "meta").mkdir()
    (tmp_path / "audio").mkdir()
    rows = [dict(filename=f"{fold}-{target}-{take}.wav", fold=fold, target=target, category=name, src_file=target)
            for fold in (1, 2) for target, name in enumerate(CLASSES) for take in "ABCD"]
    pd.DataFrame(rows).to_csv(tmp_path / "meta/esc50.csv", index=False)
    sf.write(tmp_path / "audio/tone.wav", 0.2 * np.sin(2 * np.pi * 440 * np.arange(4410) / 44_100), 44_100)
    return tmp_path


def test_folds_do_not_mix(root):
    dev, test = load_clips(root, [1]), load_clips(root, [2])
    assert len(dev) == len(test) == 200
    assert not {clip.filename for clip in dev} & {clip.filename for clip in test}
    assert [clip.id for clip in dev] == list(range(200))


def test_subsampling_is_balanced_and_reproducible(root):
    clips = load_clips(root, [1], per_class=2)
    assert np.bincount([clip.target for clip in clips]).tolist() == [2] * 50
    assert clips == load_clips(root, [1], per_class=2)


def test_rejects_metadata_in_another_class_order(root):
    table = pd.read_csv(root / "meta/esc50.csv")
    table["target"] = 49 - table.target
    table.to_csv(root / "meta/esc50.csv", index=False)
    with pytest.raises(ValueError, match="class order"):
        load_clips(root, [1])


def test_audio_is_resampled_to_48_khz(root):
    audio = load_audio(root, "tone.wav")
    assert audio.dtype == np.float32 and len(audio) == 4800
    assert np.abs(np.fft.rfft(audio)).argmax() == 44  # 440 Hz over 0.1 s
