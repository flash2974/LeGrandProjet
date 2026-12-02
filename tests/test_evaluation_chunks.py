"""Chunking must preserve paired noise realizations and predictions exactly."""

import numpy as np
import pandas as pd

from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.experiment.runner import run_full_benchmark


class TinyDataset:
    def __init__(self, start=0, stop=4):
        self.start, self.stop = start, stop

    def __len__(self):
        return self.stop-self.start

    def __getitem__(self, index):
        index += self.start
        t = np.arange(4096)/48000
        audio = (.2*np.sin(2*np.pi*(440+index*100)*t)).astype(np.float32)
        return audio,index%2,'test',dict(filename=f'{index}.wav',fold=2,src_file=index,taxonomy='test')


class DeterministicClassifier:
    def predict(self, audios):
        predictions = np.array([int(np.mean(np.square(a))>.015) for a in audios])
        return predictions, np.eye(2)[predictions]


def test_chunking_preserves_complete_experiment():
    classifier = DeterministicClassifier()
    subtractor = SpectralSubtractor()
    kwargs = dict(noise_types=['white','pink'],snr_levels_db=[0.])
    _, full = run_full_benchmark(classifier,TinyDataset(),subtractor,seed=42,**kwargs)
    parts=[]
    for start in [0,2]:
        _, part=run_full_benchmark(classifier,TinyDataset(start,start+2),subtractor,
                                  seed=42+start*1000,**kwargs)
        parts.append(part)
    chunked=pd.concat(parts,ignore_index=True)
    keys=['filename','condition','noise_type','target_snr_db']
    pd.testing.assert_frame_equal(full.sort_values(keys).reset_index(drop=True),
                                  chunked.sort_values(keys).reset_index(drop=True))
