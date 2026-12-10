
"""Extract embeddings with frozen DistilRoBERTa."""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

from src.data.preprocess_text import preprocess_text

TEXT_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"


class TextEncoder(nn.Module):
    def __init__(self, model_name=TEXT_MODEL_ID, device=None):
        super().__init__()

        if device is None:
            device = (
                "mps" if torch.backends.mps.is_available()
                else "cuda" if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        # Freeze encoder weights.
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.model.to(self.device)
        self.embedding_dim = self.model.config.hidden_size

    @torch.no_grad()
    def forward(self, texts):
        """Accept one transcript or a list; return embeddings [batch, hidden_size]."""
        if isinstance(texts, str): texts = [texts]
        texts = [preprocess_text(text) for text in texts]

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        outputs = self.model(**inputs)
        hidden_states = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        # Average valid tokens only.
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)

        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        embeddings = summed / counts

        return embeddings

if __name__ == "__main__":
    encoder = TextEncoder()

    examples = [
        "Excuse me...",
        "I'm very happy to seey ou today.",
        "Why would you do that?",
    ]

    embeddings = encoder(examples)

    print("Device:", encoder.device)
    print("Embedding dim:", encoder.embedding_dim)
    print("Output shape:", embeddings.shape)
    print("Expected shape: (3, 768)")
