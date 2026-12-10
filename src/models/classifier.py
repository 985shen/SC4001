"""Audio, text and fusion classifiers with saved normalization."""
import torch
from torch import nn

from src.models.fusion import Fusion


class EmotionClassifier(nn.Module):
    def __init__(self, model_type, audio_dim=1024, text_dim=768, hidden_dim=128,
                 dropout=0.3, num_classes=5, standardize=True):
        super().__init__()
        if model_type not in {"audio", "text", "fusion"}:
            raise ValueError(f"Unknown model type: {model_type}")
        self.config = dict(model_type=model_type, audio_dim=audio_dim, text_dim=text_dim,
                           hidden_dim=hidden_dim, dropout=dropout,
                           num_classes=num_classes, standardize=standardize)
        self.model_type = model_type
        self.standardize = standardize
        for modality, dim in (("audio", audio_dim), ("text", text_dim)):
            self.register_buffer(f"{modality}_mean", torch.zeros(dim))
            self.register_buffer(f"{modality}_scale", torch.ones(dim))
        if model_type == "fusion":
            self.fusion = Fusion(audio_dim, text_dim, hidden_dim)
            self.hidden = nn.Sequential(nn.Linear(self.fusion.output_dim, hidden_dim), nn.ReLU())
        else:
            dim = audio_dim if model_type == "audio" else text_dim
            self.hidden = nn.Sequential(nn.Linear(dim, hidden_dim), nn.ReLU())
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, num_classes)

    @torch.no_grad()
    def fit_normalization(self, audio_train, text_train):
        # Fit training rows only; save statistics in the checkpoint.
        if not self.standardize:
            return
        for name, data in (("audio", audio_train), ("text", text_train)):
            getattr(self, f"{name}_mean").copy_(data.mean(dim=0))
            getattr(self, f"{name}_scale").copy_(data.std(dim=0, unbiased=False).clamp_min(1e-6))

    def forward(self, audio=None, text=None, return_representation=False):
        if self.model_type in {"audio", "fusion"}:
            if audio is None:
                raise ValueError("This model requires audio embeddings.")
            audio = (audio - self.audio_mean) / self.audio_scale
        if self.model_type in {"text", "fusion"}:
            if text is None:
                raise ValueError("This model requires text embeddings.")
            text = (text - self.text_mean) / self.text_scale
        if self.model_type == "fusion":
            features = self.fusion(audio, text)
        else:
            features = audio if self.model_type == "audio" else text
        representation = self.hidden(features)
        logits = self.output(self.dropout(representation))
        return (logits, representation) if return_representation else logits
