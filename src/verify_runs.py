"""Check saved histories, summaries and checkpoints without test inference."""
import argparse
import csv
import math
from pathlib import Path

import torch

from src.common import ROOT, read_json


def validate_run(run_dir, summary=None):
    run_dir = Path(run_dir)
    for name in ("config.json", "metadata.json", "history.csv", "best.pt",
                 "validation_predictions.csv"):
        if not (run_dir / name).is_file():
            raise ValueError(f"{run_dir.name}: missing {name}")
    if summary is None:
        summary = read_json(run_dir / "summary.json")
    config = read_json(run_dir / "config.json")
    metadata = read_json(run_dir / "metadata.json")
    with (run_dir / "history.csv").open(newline="") as handle:
        history = list(csv.DictReader(handle))

    def require(condition, message):
        if not condition:
            raise ValueError(f"{run_dir.name}: {message}")

    require(config == summary["config"] == metadata["config"], "configuration mismatch")
    require(summary["model_type"] == config["model_type"] and summary["seed"] == config["seed"],
            "model or seed mismatch")
    require(0 < len(history) == summary["epochs_ran"] <= config["max_epochs"],
            "history length differs from epochs_ran")
    require([int(row["epoch"]) for row in history] == list(range(1, len(history) + 1)),
            "history epochs are missing, repeated or out of order")
    best, best_key, stale = None, None, 0
    for index, row in enumerate(history):
        for key, value in row.items():
            if key != "improved":
                require(math.isfinite(float(value)), f"non-finite {key} at epoch {row['epoch']}")
        key = (float(row["validation_macro_f1"]), -float(row["validation_loss"]))
        improved = best_key is None or key > best_key
        require(row["improved"] == str(improved), f"incorrect improvement flag at epoch {row['epoch']}")
        if improved:
            best, best_key, stale = row, key, 0
        else:
            stale += 1
        require(stale < config["patience"] or index == len(history) - 1,
                "history continues beyond early stopping")
    require(len(history) == config["max_epochs"] or stale == config["patience"],
            "history ends before the stopping condition")
    require(summary["early_stopped"] == (len(history) < config["max_epochs"]),
            "early_stopped disagrees with history")
    require(int(best["epoch"]) == summary["best_epoch"], "best epoch differs from history")
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    require(checkpoint["epoch"] == summary["best_epoch"], "checkpoint epoch mismatch")
    require(checkpoint["training"] == metadata, "checkpoint metadata mismatch")
    for metric in ("macro_f1", "accuracy", "loss"):
        require(float(best[f"validation_{metric}"]) == summary[f"best_validation_{metric}"]
                == checkpoint["validation_metrics"][metric], f"best {metric} mismatch")
    with (run_dir / "validation_predictions.csv").open(newline="") as handle:
        predictions = list(csv.DictReader(handle))
    require([row["utterance_id"] for row in predictions]
            == checkpoint["split_manifest"]["partitions"]["validation"]["utterance_ids"],
            "validation prediction IDs mismatch")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=ROOT / "outputs/experiments")
    args = parser.parse_args()
    runs = sorted(path for path in args.experiments.iterdir() if path.is_dir())
    if not runs:
        raise ValueError("No experiment runs found.")
    for run in runs:
        validate_run(run)
    print(f"Verified {len(runs)} runs: histories, stopping rules, summaries and checkpoints agree.")


if __name__ == "__main__":
    main()
