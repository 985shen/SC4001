"""Tune three model types, then repeat selected settings across three seeds."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from src.common import DEFAULT_FEATURES, DEFAULT_SPLIT, ROOT, json_hash, read_json, setup, write_csv, write_json
from src.data.feature_dataset import FeatureCache, validate_manifest
from src.training import checked_config, train_model
from src.verify_runs import validate_run


def run_suite(features, split, suite_path, output_dir, resume=False):
    suite = read_json(suite_path)
    setup(threads=suite["training"].get("threads", 2))
    cache, manifest = FeatureCache(features), read_json(split)
    validate_manifest(cache, manifest)
    output_dir = Path(output_dir)
    if output_dir.exists() and not resume:
        raise FileExistsError("Output already exists; use --resume or a new --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_suite = output_dir / "suite_config.json"
    if saved_suite.exists() and read_json(saved_suite) != suite:
        raise ValueError("Cannot resume with different experiment settings.")
    if resume:
        for run_dir in sorted(path for path in output_dir.iterdir() if path.is_dir()):
            if not (run_dir / "summary.json").is_file():
                raise ValueError(f"Incomplete run {run_dir}; move it aside before resuming.")
            validate_run(run_dir)
    write_json(saved_suite, suite)
    results, selection, aggregates = [], {}, []

    def run(config, run_id, phase):
        config = checked_config(config)
        run_dir = output_dir / run_id
        if resume and (run_dir / "summary.json").exists():
            metadata = read_json(run_dir / "metadata.json")
            if (read_json(run_dir / "config.json") != config
                    or metadata["split_sha256"] != json_hash(manifest)
                    or not (run_dir / "best.pt").exists()):
                raise ValueError(f"Resume artifacts do not match: {run_dir}")
            summary = validate_run(run_dir)
        else:
            if run_dir.exists():
                raise ValueError(f"Incomplete run {run_dir}; move it aside before resuming.")
            summary = train_model(cache, manifest, config, run_dir)
        row = {"run_id": run_id, "phase": phase,
               **{k: v for k, v in summary.items() if k != "config"},
               "learning_rate": config["learning_rate"], "dropout": config["dropout"],
               "class_weighted": config["class_weighted"], "selected_configuration": False}
        results.append(row)
        write_csv(output_dir / "experiment_summary.csv", results)
        print(f"Completed {len(results)} runs: {run_id}, validation macro-F1 {summary['best_validation_macro_f1']:.4f}", flush=True)
        return summary

    grid = list(itertools.product(suite["grid"]["learning_rate"], suite["grid"]["dropout"],
                                  suite["grid"]["class_weighted"]))
    for model_type in suite["models"]:
        candidates = []
        for index, (lr, dropout, weighted) in enumerate(grid):
            config = {**suite["training"], "model_type": model_type, "seed": suite["tuning_seed"],
                      "learning_rate": lr, "dropout": dropout, "class_weighted": weighted}
            run_id = f"{model_type}_tune_{index:02d}_seed{suite['tuning_seed']}"
            summary = run(config, run_id, "tuning")
            candidates.append((summary, run_id))
        # Complete ties use the first grid entry.
        winner, winner_id = max(candidates, key=lambda pair: (
            pair[0]["best_validation_macro_f1"], -pair[0]["best_validation_loss"]))
        selected_config = winner["config"]
        selected_runs = []
        for seed in suite["reporting_seeds"]:
            if seed == suite["tuning_seed"]:
                summary, run_id = winner, winner_id
            else:
                run_id = f"{model_type}_selected_seed{seed}"
                summary = run({**selected_config, "seed": seed}, run_id, "seed_repeat")
            selected_runs.append({"seed": seed, "run_id": run_id,
                                  "checkpoint": f"{run_id}/best.pt",
                                  "validation_macro_f1": summary["best_validation_macro_f1"],
                                  "validation_accuracy": summary["best_validation_accuracy"]})
        selection[model_type] = {"config": selected_config, "runs": selected_runs,
                                 "reference_seed": suite["tuning_seed"]}
        scores = np.array([item["validation_macro_f1"] for item in selected_runs])
        accuracies = np.array([item["validation_accuracy"] for item in selected_runs])
        aggregates.append({"model": model_type, "seeds": len(selected_runs),
                           "validation_macro_f1_mean": float(scores.mean()),
                           "validation_macro_f1_sample_std": float(scores.std(ddof=1)),
                           "validation_accuracy_mean": float(accuracies.mean()),
                           "validation_accuracy_sample_std": float(accuracies.std(ddof=1))})
        for row in results:
            row["selected_configuration"] = any(row["run_id"] == item["run_id"]
                                                  for model in selection.values() for item in model["runs"])
        write_csv(output_dir / "experiment_summary.csv", results)
        write_json(output_dir / "selected_models.json", {
            "schema_version": 1, "feature_fingerprint": cache.fingerprint,
            "split_sha256": json_hash(manifest),
            "note": "Paths are relative to this file. Evaluate all three seeds.",
            "models": selection})
        write_csv(output_dir / "validation_summary.csv", aggregates)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/experiments")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_suite(args.features, args.split, args.config, args.output_dir, args.resume)
