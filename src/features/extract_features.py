
"""Save aligned audio/text embeddings and labels in chunks."""

import argparse
import re
import json
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from src.data.preprocess_audio import preprocess_audio
from src.features.audio_encoder import AudioEncoder, AUDIO_MODEL_ID
from src.features.text_encoder import TextEncoder, TEXT_MODEL_ID


DATASET_ID = "AbstractTTS/IEMOCAP"
OUTPUT_DIR = Path("outputs/embeddings")

LABEL_MAP = {
    "angry": 0,
    "sad": 1,
    "neutral": 2,
    "happy": 3,
    "excited": 4
}

def get_session(file_name):
    """Read the session number from an IEMOCAP filename."""
    match = re.match(r"Ses(\d{2})", file_name)
    if match is None:
        raise ValueError(f"Invalid filename: {file_name}")
    return int(match.group(1))

def save_chunk(records, output_dir, chunk_index):
    """Save one chunk of feature records."""
    output_path = output_dir / f"features_{chunk_index:04d}.pt"
    torch.save(records, output_path)
    print(f"Saved {len(records)} samples to {output_path}")

def extract_features(output_dir=OUTPUT_DIR, chunk_size=100, max_samples=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        DATASET_ID,
        split="train",
        streaming=True
    )
    print("Loading audio encoder...")
    audio_encoder = AudioEncoder()

    print("Loading text encoder....")
    text_encoder = TextEncoder()

    records = []
    chunk_index = 0
    processed = 0
    saved = 0

    for sample in tqdm(dataset, desc="Extracting features"):
        emotion = sample["major_emotion"]
        if emotion not in LABEL_MAP:
            continue
        file_name = sample["file"]
        utterance_id = Path(file_name).stem

        waveform = preprocess_audio(sample["audio"])
        transcription = sample["transcription"]

        audio_embedding = audio_encoder(waveform).squeeze(0)
        text_embedding = text_encoder(transcription).squeeze(0)

        records.append({
            "utterance_id": utterance_id,
            "session": get_session(file_name),
            "audio_embedding": audio_embedding.cpu(),
            "text_embedding": text_embedding.cpu(),
            "label": LABEL_MAP[emotion]
        })
        processed += 1

        if len(records) >= chunk_size:
            save_chunk(records, output_dir, chunk_index)
            saved += len(records)
            records = []
            chunk_index += 1
        if max_samples is not None and processed >= max_samples:
            break

    if records:
        save_chunk(records, output_dir, chunk_index)
        saved += len(records)

    print(f"Extraction complete. Saved {saved} samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=None)

    args = parser.parse_args()

    extract_features(output_dir=args.output_dir,
                    chunk_size=args.chunk_size,
                    max_samples=args.max_samples)
