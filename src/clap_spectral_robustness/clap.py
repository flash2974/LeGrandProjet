"""Zero-shot classification with a frozen CLAP model."""

from functools import lru_cache

import numpy as np
import torch
from transformers import AutoProcessor, ClapModel

from .esc50 import CLASSES, SAMPLE_RATE
from .protocol import MODEL_NAME, PROMPT


@lru_cache(maxsize=1)
def _processor():
    return AutoProcessor.from_pretrained(MODEL_NAME)


def log_mel(audios):
    """CLAP's own front end, (n, 1, frames, 64). Runs on CPU, so it can go in worker processes."""
    features = _processor().feature_extractor(audios, sampling_rate=SAMPLE_RATE, return_tensors="np")
    return np.float32(features["input_features"])


class ZeroShotClassifier:
    def __init__(self, batch_size=32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.model = ClapModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        prompts = [PROMPT.format(name.replace("_", " ")) for name in CLASSES]
        tokens = _processor()(text=prompts, padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            self.text = self._unit(self.model.get_text_features(**tokens))
            self.scale = self.model.logit_scale_a.exp()

    @staticmethod
    def _unit(output):
        return torch.nn.functional.normalize(output.pooler_output.float(), dim=-1)

    @torch.inference_mode()
    def embed(self, features):
        """Unit-norm audio embeddings, left on the device. Half precision on GPU: 1.7x faster, labels agree to 99.9 %."""
        batches = torch.from_numpy(features).to(self.device).split(self.batch_size)
        with torch.autocast(self.device, torch.float16, enabled=self.device == "cuda"):
            outputs = [self.model.get_audio_features(input_features=batch) for batch in batches]
        return torch.cat([self._unit(output) for output in outputs])

    @torch.inference_mode()
    def classify(self, embeddings):
        """Predicted class and its softmax probability."""
        confidence, prediction = (self.scale * embeddings @ self.text.T).softmax(-1).max(-1)
        return prediction.cpu().numpy(), confidence.cpu().numpy()
