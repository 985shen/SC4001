"""Evaluate frozen selections from validated prediction exports"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.common import (CLASS_NAMES, LABEL_MAP, ROOT, DEFAULT_SPLIT, environment,
                        json_hash, read_json, portable_path, sha256_file, write_csv, write_json)

SEEDS = (42, 123, 2026)
METRICS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def metrics(truth, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=range(5), zero_division=0)
    overall = dict(zip(METRICS, [float(accuracy_score(truth, predicted)),
                                float(precision.mean()), float(recall.mean()), float(f1.mean())]))
    classes = [{'emotion': name, 'support': int(support[i]), 'precision': float(precision[i]),
                'recall': float(recall[i]), 'f1': float(f1[i])} for i, name in enumerate(CLASS_NAMES)]
    return overall, classes


def load_export(path, expected, metadata_expected):
    """Align by utterance ID, reject invalid probabilities and incomplete or mixed exports."""
    metadata = read_json(Path(path).with_suffix('.metadata.json'))
    if any(metadata.get(key) != value for key, value in metadata_expected.items()):
        raise ValueError(f'Prediction metadata mismatch: {path}')
    rows = read_csv(path)
    by_id = {row['utterance_id']: row for row in rows}
    if len(rows) != len(by_id) or set(by_id) != set(expected):
        raise ValueError(f'Prediction IDs differ from complete test split: {path}')
    ordered = [by_id[uid] for uid in expected]
    probabilities = np.array([[float(row[f'prob_{name}']) for name in CLASS_NAMES] for row in ordered])
    predicted = np.array([int(row['predicted_label']) for row in ordered])
    for uid, row in zip(expected, ordered):
        if int(row['true_label']) != expected[uid]['label'] or int(row['session']) != expected[uid]['session']:
            raise ValueError(f'Truth/session mismatch: {path}')
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1)
            or not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0)
            or not np.array_equal(predicted, probabilities.argmax(1))):
        raise ValueError(f'Invalid probabilities or argmax: {path}')
    return predicted, probabilities


def aggregate(rows, group_keys, value_keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)
    result = []
    for key, values in groups.items():
        out = dict(zip(group_keys, key))
        out['seeds'] = len(values)
        for metric in value_keys:
            array = np.array([row[metric] for row in values], dtype=float)
            out[f'{metric}_mean'] = float(array.mean())
            out[f'{metric}_sample_std'] = float(array.std(ddof=1))
        result.append(out)
    return result


def complementarity(truth, audio, text, fusion):
    groups = []
    for a, t in [(True, True), (True, False), (False, True), (False, False)]:
        mask = ((audio == truth) == a) & ((text == truth) == t)
        count = int(mask.sum())
        correct = int(((fusion == truth) & mask).sum())
        groups.append({'audio_correct': a, 'text_correct': t, 'count': count,
                       'fusion_correct': correct, 'fusion_accuracy': correct / count if count else None})
    return groups


def transitions(truth, baseline, fusion):
    corrected = (baseline != truth) & (fusion == truth)
    regressed = (baseline == truth) & (fusion != truth)
    return [{'emotion': name, 'support': int(mask.sum()),
             'corrections': int((corrected & mask).sum()),
             'regressions': int((regressed & mask).sum()),
             'net_correct': int((corrected & mask).sum() - (regressed & mask).sum())}
            for name, mask in [('all', np.ones(len(truth), dtype=bool))] +
            [(name, truth == i) for i, name in enumerate(CLASS_NAMES)]]


def evaluate(selection_path, prediction_dir, output, split=DEFAULT_SPLIT):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Evaluation output exists; use a new directory.')
    manifest = read_json(split)
    expected = {uid: {'session': 5, 'label': None}
                for uid in manifest['partitions']['test']['utterance_ids']}
    # Use the exact saved label manifest, not labels supplied by the predictions.
    split_csv = read_csv(Path(split).parent / 'test.csv')
    if len(split_csv) != len(expected) or {r['utterance_id'] for r in split_csv} != set(expected):
        raise ValueError('Test CSV differs from split manifest.')
    sessions = manifest['partitions']['test']['sessions']
    for row in split_csv:
        if int(row['session']) not in sessions or int(row['label']) not in range(5):
            raise ValueError('Invalid test split labels/session.')
        expected[row['utterance_id']] = {'session': int(row['session']), 'label': int(row['label'])}
    truth = np.array([item['label'] for item in expected.values()])
    runs, per_class, confusion_rows, predictions, sources = [], [], [], {}, []
    for prefix, source, directory, models in [('', selection_path, prediction_dir, {'audio','text','fusion'})]:
        source, directory = Path(source), Path(directory)
        selected = read_json(source)
        if (selected['split_sha256'] != json_hash(manifest)
                or selected['feature_fingerprint'] != manifest['feature_fingerprint']
                or set(selected['models']) != models):
            raise ValueError(f'Selection incompatible with split: {source}')
        sources.append({'selection': portable_path(source), 'sha256': sha256_file(source)})
        for model, entry in selected['models'].items():
            if sorted(r['seed'] for r in entry['runs']) != list(SEEDS):
                raise ValueError(f'Expected exactly three reporting seeds: {model}')
            key = prefix + model
            predictions[key] = {}
            for run in entry['runs']:
                seed = run['seed']
                checkpoint = source.parent / run['checkpoint']
                summary = read_json(checkpoint.parent / 'summary.json')
                config = read_json(checkpoint.parent / 'config.json')
                if (summary['seed'] != seed or summary['model_type'] != model
                        or config != {**entry['config'], 'seed': seed}):
                    raise ValueError('Selected checkpoint configuration mismatch.')
                from src.predict import load_checkpoint
                saved_model, saved = load_checkpoint(checkpoint)
                if (saved_model.model_type != model or saved['training']['config'] != config
                        or saved['split_manifest'] != manifest or saved['epoch'] != summary['best_epoch']):
                    raise ValueError('Checkpoint contents differ from selected configuration/split.')
                path = directory / f'{model}_seed{seed}_test.csv'
                pred, probs = load_export(path, expected, {
                    'partition': 'test', 'model_type': model, 'seed': seed, 'rows': len(truth),
                    'feature_fingerprint': selected['feature_fingerprint'],
                    'split_sha256': selected['split_sha256'], 'label_map': LABEL_MAP,
                    'epoch': summary['best_epoch'], 'checkpoint_sha256': sha256_file(checkpoint)})
                predictions[key][seed] = (pred, probs)
                scores, classes = metrics(truth, pred)
                runs.append({'model': key, 'seed': seed, 'parameters': summary['trainable_parameters'], **scores})
                per_class.extend({'model': key, 'seed': seed, **row} for row in classes)
                matrix = confusion_matrix(truth, pred, labels=range(5))
                for i, name in enumerate(CLASS_NAMES):
                    for j, target in enumerate(CLASS_NAMES):
                        confusion_rows.append({'model': key, 'seed': seed, 'true_emotion': name,
                                               'predicted_emotion': target, 'count': int(matrix[i,j]),
                                               'row_fraction': float(matrix[i,j]/matrix[i].sum())})
                sources.append({'prediction': portable_path(path), 'sha256': sha256_file(path),
                                'metadata_sha256': sha256_file(path.with_suffix('.metadata.json')),
                                'checkpoint': portable_path(checkpoint), 'checkpoint_sha256': sha256_file(checkpoint)})
    groups, changes, errors, differences = [], [], [], []
    for seed in SEEDS:
        audio, text, fusion = [predictions[m][seed][0] for m in ('audio','text','fusion')]
        groups.extend({'seed': seed, **row} for row in complementarity(truth,audio,text,fusion))
        for baseline in ('audio', 'text'):
            pred = predictions[baseline][seed][0]
            changes.extend({'baseline': baseline, 'seed': seed, **row} for row in transitions(truth,pred,fusion))
            base_metrics = metrics(truth,pred)[0]
            fusion_metrics = metrics(truth,fusion)[0]
            differences.append({'baseline': baseline, 'seed': seed,
                                **{f'delta_{m}': fusion_metrics[m]-base_metrics[m] for m in METRICS}})
        for i, uid in enumerate(expected):
            if audio[i] == text[i] == fusion[i] == truth[i]:
                continue
            row = {'seed':seed, 'utterance_id':uid, 'true_emotion':CLASS_NAMES[truth[i]]}
            for model in ('audio','text','fusion'):
                pred, probs = predictions[model][seed]
                row.update({f'{model}_prediction':CLASS_NAMES[pred[i]],
                            f'{model}_confidence':float(probs[i,pred[i]])})
            row['fusion_vs_text'] = ('correction' if text[i] != truth[i] == fusion[i] else
                                     'regression' if text[i] == truth[i] != fusion[i] else 'other')
            errors.append(row)
    overall = aggregate(runs,['model'],METRICS)
    classes = aggregate(per_class,['model','emotion'],['precision','recall','f1'])
    for row in classes:
        row['support'] = int((truth == LABEL_MAP[row['emotion']]).sum())
    deltas = aggregate(differences,['baseline'],[f'delta_{m}' for m in METRICS])
    output.mkdir(parents=True)
    tables = {'test_runs':runs,'test_summary':overall,'per_class_runs':per_class,'per_class_summary':classes,
              'confusion_matrices':confusion_rows,'complementarity':groups,'corrections_regressions':changes,
              'paired_differences':differences,'paired_difference_summary':deltas}
    if errors:
        tables['error_cases'] = errors
    for name, rows in tables.items():
        write_csv(output / f'{name}.csv',rows)
    train = read_csv(Path(split).parent/'train.csv')
    majority = int(np.bincount([int(r['label']) for r in train],minlength=5).argmax())
    summary = {'test_utterances':len(truth),'seeds':list(SEEDS),'label_map':LABEL_MAP,
               'environment':environment(),'models':overall,'runs':runs,'paired_differences':deltas,
               'train_majority_baseline':{'emotion':CLASS_NAMES[majority],
                                         **metrics(truth,np.full(len(truth),majority))[0]},
               'sources':sources}
    write_json(output/'summary.json',summary)
    #from src.report_evaluation import write_report
    #write_report(output,summary,classes,changes,groups,confusion_rows)
    for row in overall:
        print(f"{row['model']}: macro-F1={row['macro_f1_mean']:.4f} +/- {row['macro_f1_sample_std']:.4f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,default=ROOT/'outputs/experiments/selected_models.json')
    parser.add_argument('--predictions',type=Path,default=ROOT/'outputs/test_predictions')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/evaluation')
    args = parser.parse_args()
    evaluate(args.selection,args.predictions,args.output_dir)


if __name__ == '__main__':
    main()
