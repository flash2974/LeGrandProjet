"""CLAP Zero-Shot Audio Classifier module.

Leverages Hugging Face's pretrained CLAP architecture (e.g. laion/clap-htsat-unfused)
to compute text and audio embeddings in a shared multimodal space and classify audio
via cosine similarity.
"""

from typing import List, Optional, Tuple, Union
import numpy as np
import torch


class ClapZeroShotClassifier:
    """Zero-shot audio classifier using pretrained CLAP model.

    Pre-computes and caches normalized text embeddings for all target classes once,
    enabling fast, low-latency audio inference.

    Args:
        model_name: Hugging Face model repository id.
        device: 'cuda', 'cpu', or None (auto-detected).
        class_names: List of target class strings.
        prompt_template: Format string for prompts (e.g. 'this is the sound of {}').
        batch_size: Batch size for audio inference.
    """

    def __init__(
        self,
        model_name: str = "laion/clap-htsat-unfused",
        device: Optional[str] = None,
        class_names: Optional[List[str]] = None,
        prompt_template: str = "this is the sound of {}",
        batch_size: int = 32,
    ):
        from transformers import AutoProcessor, ClapModel

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        self.prompt_template = prompt_template
        self.batch_size = batch_size

        print(f"Loading CLAP model '{model_name}' on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = ClapModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self.class_names = class_names or []
        self.text_embeddings: Optional[torch.Tensor] = None

        if self.class_names:
            self.cache_text_embeddings(self.class_names, self.prompt_template)

    def cache_text_embeddings(
        self,
        class_names: List[str],
        prompt_template: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute and store normalized embeddings for all class text prompts.

        Args:
            class_names: List of class strings.
            prompt_template: Optional format string.

        Returns:
            Normalized text embeddings tensor of shape (num_classes, embed_dim).
        """
        template = prompt_template or self.prompt_template
        self.class_names = class_names
        prompts = [template.format(c.replace("_", " ")) for c in class_names]

        text_inputs = self.processor(text=prompts, padding=True, return_tensors="pt").to(self.device)

        with torch.no_grad():
            text_out = self.model.get_text_features(**text_inputs)
            if hasattr(text_out, "pooler_output") and text_out.pooler_output is not None:
                text_embeds = text_out.pooler_output
            elif isinstance(text_out, torch.Tensor):
                text_embeds = text_out
            else:
                text_embeds = text_out[0]

            # L2 normalize
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

        self.text_embeddings = text_embeds
        return self.text_embeddings

    def _predict_batch(
        self,
        audio_batch: List[np.ndarray],
        sampling_rate: int = 48000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Internal helper to predict on a single batch."""
        # Use 'audio' kwarg (or fallback to 'audios' for older transformers versions)
        try:
            audio_inputs = self.processor(
                audio=audio_batch,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            ).to(self.device)
        except (TypeError, ValueError):
            audio_inputs = self.processor(
                audios=audio_batch,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            ).to(self.device)

        with torch.no_grad():
            audio_out = self.model.get_audio_features(**audio_inputs)
            if hasattr(audio_out, "pooler_output") and audio_out.pooler_output is not None:
                audio_embeds = audio_out.pooler_output
            elif isinstance(audio_out, torch.Tensor):
                audio_embeds = audio_out
            else:
                audio_embeds = audio_out[0]

            # L2 normalize
            audio_embeds = audio_embeds / audio_embeds.norm(dim=-1, keepdim=True)

            # Cosine similarity matrix: (batch_size, num_classes)
            similarity = torch.matmul(audio_embeds, self.text_embeddings.T)

            # Temperature / logit scale
            logit_scale = getattr(self.model, "logit_scale_a", None)
            if logit_scale is not None:
                similarity = similarity * logit_scale.exp()
            else:
                similarity = similarity * 100.0

            probs = torch.softmax(similarity, dim=-1)
            preds = torch.argmax(probs, dim=-1)

        return preds.cpu().numpy(), probs.cpu().numpy()

    def predict(
        self,
        audio: Union[np.ndarray, List[np.ndarray]],
        sampling_rate: int = 48000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict class indices and probability distributions for audio input(s).

        Processes inputs in batches to avoid GPU out-of-memory.

        Args:
            audio: Single 1D audio waveform array or list of arrays.
            sampling_rate: Audio sampling rate in Hz (default: 48000).

        Returns:
            predicted_classes: 1D array of predicted class indices.
            probabilities: 2D array of predicted class probabilities of shape (N, num_classes).
        """
        if self.text_embeddings is None:
            raise ValueError("Text embeddings have not been cached. Call cache_text_embeddings() first.")

        if isinstance(audio, np.ndarray) and audio.ndim == 1:
            audio_list = [audio]
        elif isinstance(audio, list):
            audio_list = audio
        else:
            raise ValueError("Audio must be a 1D numpy array or a list of 1D numpy arrays.")

        all_preds = []
        all_probs = []

        for i in range(0, len(audio_list), self.batch_size):
            chunk = audio_list[i : i + self.batch_size]
            preds_chunk, probs_chunk = self._predict_batch(chunk, sampling_rate=sampling_rate)
            all_preds.append(preds_chunk)
            all_probs.append(probs_chunk)

        predicted_classes = np.concatenate(all_preds, axis=0)
        probabilities = np.concatenate(all_probs, axis=0)

        return predicted_classes, probabilities
