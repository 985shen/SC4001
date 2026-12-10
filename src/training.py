"""Train and validate models without test-set inference."""
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.common import CLASS_NAMES, LABEL_MAP, environment, json_hash, setup, write_csv, write_json
from src.data.feature_dataset import FeatureDataset, class_weights, validate_manifest
from src.models.classifier import EmotionClassifier
from src.verify_runs import validate_run

DEFAULT_CONFIG = {"model_type": "fusion", "hidden_dim": 128, "dropout": 0.3,
                  "standardize": True, "learning_rate": 0.001, "weight_decay": 0.0001,
                  "batch_size": 64, "max_epochs": 50, "patience": 7,
                  "class_weighted": False, "seed": 42, "threads": 2, "device": "cpu"}


def checked_config(overrides):
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    config = {**DEFAULT_CONFIG, **overrides}
    if config["model_type"] not in {"audio", "text", "fusion"}:
        raise ValueError("model_type must be audio, text or fusion.")
    for key in ("hidden_dim", "batch_size", "max_epochs", "patience", "threads"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if not 0 <= config["dropout"] < 1 or config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid dropout, learning rate or weight decay.")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32-1.")
    for key in ("standardize", "class_weighted"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean.")
    return config


def classification_metrics(labels, predictions):
    return {"accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, labels=list(range(5)),
                                       average="macro", zero_division=0))}


def run_epoch(model, loader, device, weights=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_ce, total_objective, denominator = 0.0, 0.0, 0.0
    targets, probabilities, ids, sessions = [], [], [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            audio, text = batch["audio"].to(device), batch["text"].to(device)
            labels = batch["label"].to(device)
            logits = model(audio, text)
            ce = F.cross_entropy(logits, labels, reduction="none")
            sample_weights = torch.ones_like(ce) if weights is None else weights[labels]
            weighted_sum = (ce * sample_weights).sum()
            loss = weighted_sum / sample_weights.sum()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training/validation loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_ce += float(ce.detach().sum())
            total_objective += float(weighted_sum.detach())
            denominator += float(sample_weights.sum())
            targets.extend(labels.detach().cpu().tolist())
            probabilities.append(logits.detach().softmax(dim=-1).cpu())
            ids.extend(batch["utterance_id"])
            sessions.extend(batch["session"].tolist())
    probabilities = torch.cat(probabilities).numpy()
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(targets, predictions)
    # Unweighted CE is comparable across weighted/unweighted experiments.
    metrics.update(loss=total_ce / len(targets), objective_loss=total_objective / denominator)
    return metrics, {"ids": ids, "sessions": sessions, "labels": targets,
                     "probabilities": probabilities, "predictions": predictions}


def prediction_rows(result):
    rows = []
    for i, uid in enumerate(result["ids"]):
        row = {"utterance_id": uid, "session": result["sessions"][i],
               "true_label": result["labels"][i], "predicted_label": int(result["predictions"][i])}
        row.update({f"prob_{name}": float(result["probabilities"][i, j])
                    for j, name in enumerate(CLASS_NAMES)})
        rows.append(row)
    return rows


def train_model(cache, manifest, overrides, output_dir, verbose=True):
    config = checked_config(overrides)
    validate_manifest(cache, manifest)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    device = setup(config["seed"], config["threads"], config["device"])
    train_ids = manifest["partitions"]["train"]["utterance_ids"]
    validation_ids = manifest["partitions"]["validation"]["utterance_ids"]
    train_indices = [cache.index[uid] for uid in train_ids]
    train_labels = cache.labels[train_indices]
    model = EmotionClassifier(config["model_type"], hidden_dim=config["hidden_dim"],
                              dropout=config["dropout"], standardize=config["standardize"])
    model.fit_normalization(cache.audio[train_indices], cache.text[train_indices])
    model.to(device)
    weights = class_weights(train_labels).to(device) if config["class_weighted"] else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(FeatureDataset(cache, train_ids), batch_size=config["batch_size"],
                              shuffle=True, generator=generator, num_workers=0)
    validation_loader = DataLoader(FeatureDataset(cache, validation_ids),
                                   batch_size=config["batch_size"], shuffle=False, num_workers=0)
    metadata = {"config": config, "environment": environment(), "device_used": str(device),
                "feature_fingerprint": cache.fingerprint, "feature_sources": cache.sources,
                "split_sha256": json_hash(manifest), "label_map": LABEL_MAP,
                "train_class_counts": torch.bincount(train_labels, minlength=5).tolist(),
                "class_weights": weights.cpu().tolist() if weights is not None else None,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "selection_rule": "Highest validation macro-F1; exact ties use lower validation CE.",
                "normalization": "Training-only per-feature mean/std (population std, floor 1e-6)."
                                 if config["standardize"] else "None"}
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "metadata.json", metadata)
    best_key, best_state, best_metrics, best_epoch = None, None, None, None
    history, stale = [], 0
    started = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        epoch_start = time.perf_counter()
        train_metrics, _ = run_epoch(model, train_loader, device, weights, optimizer)
        validation_metrics, _ = run_epoch(model, validation_loader, device, weights)
        key = (validation_metrics["macro_f1"], -validation_metrics["loss"])
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_metrics, best_epoch = key, validation_metrics.copy(), epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            stale = 0
            torch.save({"schema_version": 1, "model_config": model.config,
                        "model_state_dict": best_state, "training": metadata,
                        "split_manifest": manifest, "epoch": epoch,
                        "validation_metrics": best_metrics, "label_map": LABEL_MAP},
                       output_dir / "best.pt")
        else:
            stale += 1
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"validation_{k}": v for k, v in validation_metrics.items()},
               "learning_rate": config["learning_rate"], "improved": improved,
               "seconds": time.perf_counter() - epoch_start}
        history.append(row)
        write_csv(output_dir / "history.csv", history)
        if verbose and (epoch == 1 or epoch % 10 == 0 or stale >= config["patience"]):
            print(f"{output_dir.name}: epoch {epoch}, val macro-F1={key[0]:.4f}, best={best_key[0]:.4f}", flush=True)
        if stale >= config["patience"]:
            break
    # Verify that saved weights reproduce validation predictions.
    model.load_state_dict(best_state)
    _, reference = run_epoch(model, validation_loader, device, weights)
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
    restored = EmotionClassifier(**checkpoint["model_config"]).to(device)
    restored.load_state_dict(checkpoint["model_state_dict"])
    restored_metrics, restored_predictions = run_epoch(restored, validation_loader, device, weights)
    reload_exact = bool(np.array_equal(reference["probabilities"], restored_predictions["probabilities"]))
    if not reload_exact or restored_metrics != best_metrics:
        raise RuntimeError("Reloaded checkpoint failed validation reproduction.")
    write_csv(output_dir / "validation_predictions.csv", prediction_rows(restored_predictions))
    summary = {"model_type": config["model_type"], "seed": config["seed"],
               "best_epoch": best_epoch, "epochs_ran": len(history),
               "early_stopped": len(history) < config["max_epochs"],
               "best_validation_macro_f1": best_metrics["macro_f1"],
               "best_validation_accuracy": best_metrics["accuracy"],
               "best_validation_loss": best_metrics["loss"],
               "trainable_parameters": metadata["trainable_parameters"],
               "checkpoint_reload_exact": reload_exact,
               "elapsed_seconds": time.perf_counter() - started,
               "test_evaluated": False, "config": config}
    write_csv(output_dir / "history.csv", history)
    validate_run(output_dir, summary)
    write_json(output_dir / "summary.json", summary)
    return summary
