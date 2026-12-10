"""Read and validate saved experiment data without running inference."""
import csv
import json
from pathlib import Path
import numpy as np

MODELS = ("audio", "text", "fusion")
MODEL_NAMES = ("Audio-only", "Text-only", "Audio–text fusion")
SEEDS = (42, 123, 2026)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def class_names(root):
    mapping = read_json(root / "outputs/splits/label_map.json")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Labels must be consecutive integers starting at zero.")
    return [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]


def split_rows(root, split):
    rows = read_csv(root / f"outputs/splits/{split}.csv")
    if not rows or len({row['utterance_id'] for row in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate IDs in {split} split.")
    size = len(class_names(root))
    if any(not 0 <= int(row['label']) < size for row in rows):
        raise ValueError(f"Unknown label in {split} split.")
    return rows


def selection(root, path=None):
    path = Path(path) if path else root / "outputs/experiments/selected_models.json"
    result = read_json(path)
    if set(result['models']) != set(MODELS):
        raise ValueError("Expected audio, text and fusion selections.")
    for model in MODELS:
        runs = result['models'][model]['runs']
        if sorted(run['seed'] for run in runs) != sorted(SEEDS):
            raise ValueError(f"Expected exactly seeds {SEEDS} for {model}.")
    return path, result


def confusion(labels, predicted, size):
    labels = np.asarray(labels, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    if labels.shape != predicted.shape or labels.ndim != 1 or not len(labels):
        raise ValueError("Expected nonempty, equally sized label arrays.")
    if np.any(labels < 0) or np.any(labels >= size) or np.any(predicted < 0) or np.any(predicted >= size):
        raise ValueError("Prediction labels are outside the label map.")
    return np.bincount(labels * size + predicted, minlength=size * size).reshape(size, size)


def scores(matrix):
    support = matrix.sum(axis=1)
    denominator = support + matrix.sum(axis=0)
    f1 = np.divide(2 * np.diag(matrix), denominator,
                   out=np.zeros(len(matrix), dtype=float), where=denominator != 0)
    return float(np.trace(matrix) / matrix.sum()), float(f1.mean()), f1


def prediction_matrix(path, expected, size):
    rows = read_csv(path)
    by_id = {row['utterance_id']: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != {row['utterance_id'] for row in expected}:
        raise ValueError(f"Prediction IDs do not match the complete split: {path}")
    truth, predicted = [], []
    for item in expected:
        row = by_id[item['utterance_id']]
        if int(row['true_label']) != int(item['label']) or int(row['session']) != int(item['session']):
            raise ValueError(f"Prediction labels or sessions disagree with split: {path}")
        truth.append(int(row['true_label']))
        predicted.append(int(row['predicted_label']))
    return confusion(truth, predicted, size)


def selected_runs(root, selection_path=None):
    path, chosen = selection(root, selection_path)
    expected = split_rows(root, 'validation')
    size = len(class_names(root))
    result = {}
    for model in MODELS:
        result[model] = []
        for run in sorted(chosen['models'][model]['runs'], key=lambda item: item['seed']):
            folder = (path.parent / run['checkpoint']).parent
            summary = read_json(folder / 'summary.json')
            history = read_csv(folder / 'history.csv')
            if summary['seed'] != run['seed'] or summary['model_type'] != model:
                raise ValueError(f"Run identity mismatch: {folder}")
            epochs = [int(row['epoch']) for row in history]
            if epochs != list(range(1, len(history) + 1)) or len(history) != summary['epochs_ran']:
                raise ValueError(f"Invalid history epochs: {folder}")
            best = max(history, key=lambda row: (float(row['validation_macro_f1']), -float(row['validation_loss'])))
            if int(best['epoch']) != summary['best_epoch']:
                raise ValueError(f"Best epoch disagrees with history: {folder}")
            matrix = prediction_matrix(folder / 'validation_predictions.csv', expected, size)
            accuracy, macro_f1, _ = scores(matrix)
            for metric, value in [('accuracy', accuracy), ('macro_f1', macro_f1)]:
                recorded = [run[f'validation_{metric}'], summary[f'best_validation_{metric}'], float(best[f'validation_{metric}'])]
                if not np.allclose(recorded, value, rtol=0, atol=1e-10):
                    raise ValueError(f"Inconsistent {metric}: {folder}")
            result[model].append({'run': run, 'summary': summary, 'history': history,
                                  'accuracy': accuracy, 'macro_f1': macro_f1})
    return path, chosen, result
