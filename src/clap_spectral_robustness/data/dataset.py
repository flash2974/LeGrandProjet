"""ESC-50 loading with official folds and reproducible balanced subsampling."""

import csv
import math
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np

from .prompts import ESC50_CLASSES, CLASS_TO_CATEGORY


def download_and_extract_esc50(data_dir='data/ESC-50'):
    """Download the official archive and extract only its metadata and WAV files."""
    destination = Path(data_dir)
    if (destination / 'meta/esc50.csv').exists() and (destination / 'audio').is_dir():
        return destination
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / 'esc50.zip'
        urllib.request.urlretrieve(
            'https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip', archive
        )
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                parts = Path(member.filename).parts
                if member.is_dir() or len(parts) != 3:
                    continue
                folder, name = parts[1:]
                if not ((folder == 'meta' and name == 'esc50.csv')
                        or (folder == 'audio' and name.endswith('.wav'))):
                    continue
                target = destination / folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as incoming, target.open('wb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
    return destination


class ESC50Dataset:
    def __init__(self, data_dir='data/ESC-50', folds=None, samples_per_class=None,
                 seed=42, target_sr=48000):
        self.data_dir = Path(data_dir)
        self.target_sr = int(target_sr)
        if self.target_sr <= 0:
            raise ValueError('target_sr must be positive')
        selected_folds = set(range(1, 6) if folds is None else folds)
        if not selected_folds or not selected_folds <= set(range(1, 6)):
            raise ValueError('folds must be a nonempty subset of 1..5')
        if samples_per_class is not None and samples_per_class < 1:
            raise ValueError('samples_per_class must be positive')
        with (self.data_dir / 'meta/esc50.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.metadata = []
        for row in rows:
            row['fold'], row['target'] = int(row['fold']), int(row['target'])
            target = row['target']
            if not 0 <= target < 50 or ESC50_CLASSES[target] != row['category']:
                raise ValueError(f'Invalid target/category mapping: {row}')
            if row['fold'] in selected_folds:
                row['taxonomy'] = CLASS_TO_CATEGORY[row['category']]
                self.metadata.append(row)
        self.metadata.sort(key=lambda row: row['filename'])
        if samples_per_class is not None:
            rng = np.random.default_rng(seed)
            selected = []
            for target in range(50):
                candidates = [row for row in self.metadata if row['target'] == target]
                if len(candidates) < samples_per_class:
                    raise ValueError(f'Class {target}: insufficient samples for balanced selection')
                indices = rng.choice(len(candidates), samples_per_class, replace=False)
                selected.extend(candidates[i] for i in indices)
            self.metadata = sorted(selected, key=lambda row: row['filename'])
        for row in self.metadata:
            if not (self.data_dir / 'audio' / row['filename']).is_file():
                raise FileNotFoundError(self.data_dir / 'audio' / row['filename'])

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        import soundfile as sf
        from scipy.signal import resample_poly

        row = self.metadata[index]
        audio, sr = sf.read(self.data_dir / 'audio' / row['filename'], dtype='float32')
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != self.target_sr:
            divisor = math.gcd(sr, self.target_sr)
            audio = resample_poly(audio, self.target_sr // divisor, sr // divisor)
        return audio.astype(np.float32), row['target'], row['category'], dict(row)
