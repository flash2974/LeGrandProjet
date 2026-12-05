"""ESC-50: class names, official folds, balanced subsampling and audio loading."""

import shutil
import tempfile
import urllib.request
import zipfile
from math import gcd
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

ARCHIVE_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
SAMPLE_RATE = 48_000  # expected by CLAP; ESC-50 is distributed at 44.1 kHz

# Official target order: CLASSES[target] is the category name.
GROUPS = {
    "animals": ["dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow"],
    "nature": ["rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds",
               "water_drops", "wind", "pouring_water", "toilet_flush", "thunderstorm"],
    "human": ["crying_baby", "sneezing", "clapping", "breathing", "coughing", "footsteps",
              "laughing", "brushing_teeth", "snoring", "drinking_sipping"],
    "domestic": ["door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks", "can_opening",
                 "washing_machine", "vacuum_cleaner", "clock_alarm", "clock_tick", "glass_breaking"],
    "urban": ["helicopter", "chainsaw", "siren", "car_horn", "engine",
              "train", "church_bells", "airplane", "fireworks", "hand_saw"],
}
CLASSES = [name for names in GROUPS.values() for name in names]


def download(root):
    """Fetch the official archive, keeping only the metadata and the WAV files."""
    root = Path(root)
    if (root / "meta/esc50.csv").exists() and len(list((root / "audio").glob("*.wav"))) == 2000:
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "esc50.zip"
        urllib.request.urlretrieve(ARCHIVE_URL, archive)
        with zipfile.ZipFile(archive) as source:
            for member in source.namelist():
                folder, name = Path(member).parts[-2:] if len(Path(member).parts) == 3 else ("", "")
                if (folder, name) == ("meta", "esc50.csv") or (folder == "audio" and name.endswith(".wav")):
                    (root / folder).mkdir(parents=True, exist_ok=True)
                    with source.open(member) as src, (root / folder / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)


class Clip(NamedTuple):
    id: int  # position in the sorted selection, which fixes the noise drawn for the clip
    filename: str
    target: int
    source: int  # Freesound recording the clip was cut from; several clips can share one


def load_clips(root, folds, per_class=None, seed=42):
    """Clips of the given folds sorted by filename, optionally `per_class` random ones per class."""
    table = pd.read_csv(Path(root) / "meta/esc50.csv")
    if [CLASSES[t] for t in table.target] != table.category.tolist():
        raise ValueError("esc50.csv does not follow the official class order")
    table = table[table.fold.isin(folds)]
    if per_class is not None:
        table = table.groupby("target").sample(per_class, random_state=seed)
    table = table.sort_values("filename")
    return [Clip(i, *row) for i, row in enumerate(zip(table.filename, table.target, table.src_file))]


def load_audio(root, filename):
    """Mono float32 waveform at 48 kHz."""
    audio, rate = sf.read(Path(root) / "audio" / filename, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        common = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // common, rate // common)
    return audio.astype(np.float32)
