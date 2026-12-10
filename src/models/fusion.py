
"""Project audio and text features, then concatenate them."""
import torch
import torch.nn as nn

class Fusion(nn.Module):
    def __init__(self, audio_dim=1024, text_dim=768, projection_dim=128):
        super().__init__()

        self.audio_projection = nn.Sequential(
            nn.Linear(audio_dim, projection_dim),
            nn.ReLU()
        )
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, projection_dim),
            nn.ReLU()
        )
        self.output_dim = projection_dim * 2

    def forward(self, audio_embedding, text_embedding):
        audio_features = self.audio_projection(audio_embedding)
        text_features = self.text_projection(text_embedding)

        return torch.cat([audio_features, text_features], dim=-1)


if __name__ == "__main__":
    fusion = Fusion()

    audio = torch.randn(4, 1024)
    text = torch.randn(4, 768)

    fused = fusion(audio, text)

    print("Audio shape:", audio.shape)
    print("Text shape:", text.shape)
    print("Fused shape:", fused.shape)
    print("Output dimension:", fusion.output_dim)
