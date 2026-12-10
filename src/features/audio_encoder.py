
"""Extract embeddings with a frozen Wav2Vec2 backbone."""

import torch
import torch.nn as nn
from transformers import Wav2Vec2ForCTC, AutoFeatureExtractor

AUDIO_MODEL_ID = "r-f/wav2vec-english-speech-emotion-recognition"

class AudioEncoder(nn.Module):
    def __init__(self, model_name=AUDIO_MODEL_ID, device=None):
        super().__init__()

        if device is None:
            device = (
                "mps" if torch.backends.mps.is_available()
                else "cuda" if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        checkpoint = Wav2Vec2ForCTC.from_pretrained(model_name)
        # Keep the pretrained backbone.
        self.model = checkpoint.wav2vec2
        del checkpoint

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.model.to(self.device)
        self.embedding_dim = self.model.config.hidden_size

    @torch.no_grad()
    def forward(self, waveforms):
        """Accept 16 kHz waveforms; return embeddings shaped [batch, hidden_size]."""
        if isinstance(waveforms, torch.Tensor):
            if waveforms.ndim == 1:
                waveforms = [waveforms]
            elif waveforms.ndim == 2:
                waveforms = list(waveforms)
            else:
                raise ValueError("Expected a 1D or 2D waveform tensor.")

        arrays = [waveform.detach().cpu().float().numpy() for waveform in waveforms]

        inputs = self.feature_extractor(
            arrays,
            sampling_rate=16000,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        input_values = inputs["input_values"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        outputs = self.model(input_values=input_values, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state

        # Convert waveform lengths to frame counts.
        input_lengths = attention_mask.sum(dim=1)
        output_lengths = self.model._get_feat_extract_output_lengths(input_lengths)

        time_steps = hidden_states.size(1)
        frame_indices = torch.arange(time_steps, device=self.device).unsqueeze(0)

        frame_mask = frame_indices < output_lengths.unsqueeze(1)
        frame_mask = frame_mask.unsqueeze(-1).to(hidden_states.dtype)

        summed = (hidden_states * frame_mask).sum(dim=1)
        counts = frame_mask.sum(dim=1).clamp(min=1)
        embeddings = summed / counts

        return embeddings

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self


if __name__ == "__main__":
    encoder = AudioEncoder()

    # Example waveforms.
    waveforms = [torch.randn(16000 * 2), torch.randn(16000 * 3)]

    embeddings = encoder(waveforms)

    print("Device:", encoder.device)
    print("Embedding dim:", encoder.embedding_dim)
    print("Output shape:", embeddings.shape)
