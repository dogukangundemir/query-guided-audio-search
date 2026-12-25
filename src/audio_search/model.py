"""CLAP audio-text model, loaded from a local folder."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel


def log_mel(wave: np.ndarray, filters: np.ndarray) -> torch.Tensor:
    """Log-mel spectrogram in decibels, shaped (frames, mel bands)."""
    samples = torch.tensor(wave, dtype=torch.float32)
    spectrum = torch.stft(samples, 1024, 480, window=torch.hann_window(1024), return_complex=True)
    mel = spectrum.abs().square().T @ torch.tensor(filters, dtype=torch.float32)
    return 10 * torch.log10(mel.clamp(min=1e-10))


class ClapEncoder:
    """Maps audio windows and texts to unit vectors in one shared space."""

    def __init__(self, folder: Path) -> None:
        self.model = ClapModel.from_pretrained(folder, local_files_only=True).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.filters = ClapFeatureExtractor.from_pretrained(folder).mel_filters

    @torch.inference_mode()
    def embed_audio(self, window: np.ndarray) -> np.ndarray:
        """Embed one 10-second window of 48 kHz audio."""
        # The model takes four views per input; for audio of at most 10 s they are identical.
        views = log_mel(window, self.filters).repeat(1, 4, 1, 1)
        # The library marks one input per batch as longer at random; False keeps scores repeatable.
        is_longer =torch.zeros((1, 1), dtype=torch.bool)
        return _unit(self.model.get_audio_features(input_features=views, is_longer=is_longer))[0]

    @torch.inference_mode()
    def embed_text(self, texts: list[str]) -> np.ndarray:
        """Embed texts, one row per text."""
        tokens = self.tokenizer(texts, padding=True, return_tensors="pt")
        return _unit(self.model.get_text_features(**tokens))


def _unit(output: object) -> np.ndarray:
    """Normalise features; newer library versions wrap them in an output object."""
    features = getattr(output, "pooler_output", output)
    return torch.nn.functional.normalize(features, dim=-1).numpy()
