"""Export model predictions and hidden representations."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.common import DEFAULT_FEATURES, LABEL_MAP, json_hash, read_json, setup, portable_path, sha256_file, write_csv, write_json
from src.data.feature_dataset import FeatureCache, FeatureDataset, validate_manifest
from src.models.classifier import EmotionClassifier
from src.training import prediction_rows


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema_version") != 1 or checkpoint.get("label_map") != LABEL_MAP:
        raise ValueError("Unsupported checkpoint schema or label order.")
    if json_hash(checkpoint["split_manifest"]) != checkpoint["training"]["split_sha256"]:
        raise ValueError("Checkpoint partition metadata is inconsistent.")
    model = EmotionClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


@torch.inference_mode()
def predict_embeddings(model, audio=None, text=None):
    """Return CPU probabilities [N, 5], labels [N] and hidden vectors [N, hidden_dim] with normalization."""
    device = next(model.parameters()).device
    if audio is not None:
        audio = torch.as_tensor(audio, dtype=torch.float32, device=device)
    if text is not None:
        text = torch.as_tensor(text, dtype=torch.float32, device=device)
    for name, data, dim in (("audio", audio, model.config["audio_dim"]),
                            ("text", text, model.config["text_dim"])):
        if data is not None and (data.ndim != 2 or data.shape[1] != dim or not torch.isfinite(data).all()):
            raise ValueError(f"Expected finite {name} embeddings with shape [N, {dim}].")
    if audio is not None and text is not None and len(audio) != len(text):
        raise ValueError("Audio and text batch sizes differ.")
    model.eval()
    logits, representation = model(audio, text, return_representation=True)
    probabilities = logits.softmax(dim=-1).cpu()
    return {"probabilities": probabilities, "predicted_labels": probabilities.argmax(dim=-1),
            "representations": representation.cpu()}


def export_predictions(checkpoint_path, cache, partition, output, device="cpu",
                       representations=None, batch_size=64):
    output = Path(output)
    metadata_path = output.with_suffix(".metadata.json")
    targets = [output, metadata_path] + ([Path(representations)] if representations else [])
    if any(path.exists() for path in targets):
        raise FileExistsError("Prediction output exists; choose a new path.")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    manifest = checkpoint["split_manifest"]
    validate_manifest(cache, manifest)
    ids = manifest["partitions"][partition]["utterance_ids"]
    loader = DataLoader(FeatureDataset(cache, ids), batch_size=batch_size, shuffle=False)
    result = {"ids": [], "sessions": [], "labels": [], "probabilities": [], "predictions": []}
    vectors = []
    for batch in loader:
        prediction = predict_embeddings(model, batch["audio"], batch["text"])
        result["ids"].extend(batch["utterance_id"])
        result["sessions"].extend(batch["session"].tolist())
        result["labels"].extend(batch["label"].tolist())
        result["probabilities"].append(prediction["probabilities"].numpy())
        result["predictions"].extend(prediction["predicted_labels"].tolist())
        if representations:
            vectors.append(prediction["representations"].numpy())
    result["probabilities"] = np.concatenate(result["probabilities"])
    write_csv(output, prediction_rows(result))
    if representations:
        representations = Path(representations)
        representations.parent.mkdir(parents=True, exist_ok=True)
        # Save arrays without pickled objects.
        with representations.open("wb") as handle:
            np.savez_compressed(handle, representations=np.concatenate(vectors),
                                utterance_id=np.asarray(result["ids"]),
                                session=np.asarray(result["sessions"]),
                                true_label=np.asarray(result["labels"]))
    write_json(metadata_path, {"checkpoint": portable_path(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path), "partition": partition,
                              "model_type": model.model_type, "seed": checkpoint["training"]["config"]["seed"],
                              "epoch": checkpoint["epoch"], "rows": len(ids),
                              "label_map": LABEL_MAP, "feature_fingerprint": cache.fingerprint,
                              "split_sha256": json_hash(manifest),
                              "representation": f"{model.config['hidden_dim']}"})
    print(f"Saved {len(ids)} {partition} predictions to {output}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--selection", type=Path, help="Export every selected model/seed")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--output", type=Path, help="CSV path for a checkpoint.")
    parser.add_argument("--output-dir", type=Path, help="Directory for --selection")
    parser.add_argument("--representations", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.checkpoint and (not args.output or args.output_dir):
        parser.error("--checkpoint requires --output, without --output-dir")
    if args.selection and (not args.output_dir or args.output):
        parser.error("--selection requires --output-dir, without --output")
    device = setup(device=args.device)
    cache = FeatureCache(args.features)
    jobs = []
    if args.selection:
        selection = read_json(args.selection)
        if selection["feature_fingerprint"] != cache.fingerprint:
            raise ValueError("Selected models trained on a different feature cache")
        for model_type, entry in selection["models"].items():
            for run in entry["runs"]:
                checkpoint = args.selection.parent / run["checkpoint"]
                output = args.output_dir / f"{model_type}_seed{run['seed']}_{args.split}.csv"
                jobs.append((checkpoint, output))
    else:
        jobs.append((args.checkpoint, args.output))
    # Check every output path before exporting.
    for _, output in jobs:
        paths = [output, output.with_suffix(".metadata.json")]
        if args.representations:
            paths.append(output.with_suffix(".npz"))
        if any(path.exists() for path in paths):
            raise FileExistsError(f"Output already exists for {output}.")
    for checkpoint, output in jobs:
        export_predictions(checkpoint, cache, args.split, output, device,
                           output.with_suffix(".npz") if args.representations else None,
                           args.batch_size)


if __name__ == "__main__":
    main()
