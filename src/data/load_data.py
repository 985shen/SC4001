"""Stream and inspect IEMOCAP records."""

import argparse
from itertools import islice

from datasets import load_dataset

DATASET = "AbstractTTS/IEMOCAP"

def inspect_iemocap(split="train", no_samples=3):
    """Print metadata for the requested number of samples."""
    ds = load_dataset(DATASET, split=split, streaming=True)

    # Inspect metadata without decoding audio.
    from datasets import Audio
    ds = ds.cast_column("audio", Audio(decode=False))

    print(f"Dataset: {DATASET}", flush=True)
    print(f"Split: {split}", flush=True)
    print(f"Features: {ds.features}", flush=True)

    iterator = iter(ds)
    for index in range(no_samples):
        print(f"\nInspecting sample {index+1}.", flush=True)
        try:
            sample = next(iterator)
        except StopIteration:
            print("End of dataset!", flush=True)
            break
        print(f"\nSample {index+1}")
        print("File:", sample["file"])
        print("Gender:", sample["gender"])
        print("Emotion:", sample["major_emotion"])
        print("Transcript:", sample["transcription"])

    print("\nDone!", flush=True)

def iterate_iemocap(split="train", limit=None):
    """Yield streamed samples, optionally limited in count."""
    ds = load_dataset(DATASET, split=split, streaming=True)
    iterator = iter(ds)
    if limit is not None:
        iterator = islice(iterator, limit)
    yield from iterator

if __name__=="__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--split", default="train")
    parser.add_argument("--samples", type=int, default=3)

    args = parser.parse_args()
    inspect_iemocap(split=args.split, no_samples=args.samples)
