"""Run nine-checkpoint evaluation."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from src.common import (ROOT, DEFAULT_FEATURES, DEFAULT_SPLIT, environment, json_hash,
                        read_json, portable_path, sha256_file, setup, write_json)
from src.data.feature_dataset import FeatureCache, validate_manifest
from src.predict import export_predictions, load_checkpoint
from src.verify_runs import validate_run
from src.evaluate import evaluate, SEEDS, read_csv


def run(features=DEFAULT_FEATURES, selection=ROOT/'outputs/experiments/selected_models.json',
        output=ROOT/'outputs/evaluation', split=DEFAULT_SPLIT):
    output, selection, split = Path(output), Path(selection), Path(split)
    if output.exists():
        raise FileExistsError('Output exists; use a fresh --output-dir to preserve results.')
    setup()
    cache = FeatureCache(features)
    manifest, chosen = read_json(split), read_json(selection)
    validate_manifest(cache, manifest)
    if (set(chosen['models']) != {'audio', 'text', 'fusion'}
            or chosen['split_sha256'] != json_hash(manifest)
            or chosen['feature_fingerprint'] != cache.fingerprint):
        raise ValueError('Selection does not match the fixed three-model experiment.')
    if {k: v['sessions'] for k, v in manifest['partitions'].items()} != {
            'train': [1, 2, 3], 'validation': [4], 'test': [5]}:
        raise ValueError('Expected Sessions 1–3 train, 4 validation, 5 test.')
    jobs = []
    frozen = []
    for kind, entry in chosen['models'].items():
        if sorted(r['seed'] for r in entry['runs']) != list(SEEDS):
            raise ValueError('Expected all three prespecified seeds for each model.')
        for selected in entry['runs']:
            checkpoint = selection.parent / selected['checkpoint']
            summary = validate_run(checkpoint.parent)
            model, saved = load_checkpoint(checkpoint)
            config = {**entry['config'], 'seed': selected['seed']}
            if (saved['split_manifest'] != manifest or saved['training']['config'] != config
                    or summary['config'] != config or model.model_type != kind):
                raise ValueError('Selected checkpoint configuration or partition differs.')
            jobs.append((kind, selected['seed'], checkpoint))
            frozen.append({'model': kind, 'seed': selected['seed'],
                           'checkpoint': portable_path(checkpoint), 'sha256': sha256_file(checkpoint)})
    output.mkdir(parents=True)
    write_json(output/'selection_freeze.json', {
        'recorded_before_test_inference_utc': datetime.now(timezone.utc).isoformat(),
        'selection': portable_path(selection), 'selection_sha256': sha256_file(selection),
        'split_sha256': json_hash(manifest), 'feature_fingerprint': cache.fingerprint,
        'checkpoints': frozen, 'environment': environment(),
        'protocol': 'Nine existing checkpoints; five classes; no training, ensembling or test selection; '
                    'per-seed metrics then mean/sample SD; per-emotion and paired error analysis.'})
    predictions = output/'predictions'
    for kind, seed, checkpoint in jobs:
        export_predictions(checkpoint, cache, 'test', predictions/f'{kind}_seed{seed}_test.csv')
    if sha256_file(selection) != read_json(output/'selection_freeze.json')['selection_sha256']:
        raise ValueError('Selection changed during inference.')
    summary = evaluate(selection, predictions, output/'analysis', split)
    from visualisation.style import setup as setup_style
    from visualisation.evaluation_results import generate as standard_figures
    from visualisation.evaluation_analysis import generate as analysis_figures
    setup_style()
    files, status = standard_figures(split.parents[2], output/'figures', chosen, predictions, selection)
    if status['status'] != 'generated':
        raise ValueError('Complete evaluation figures were not generated.')
    changes = read_csv(output/'analysis/corrections_regressions.csv')
    groups = read_csv(output/'analysis/complementarity.csv')
    files += analysis_figures(output/'figures', summary, changes, groups)
    write_json(output/'figures/generation_status.json', {'generated_files': files, **status})
    #print(f"Report: {output/'analysis/REPORT_EVALUATION.md'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=DEFAULT_FEATURES)
    parser.add_argument('--selection', type=Path, default=ROOT/'outputs/experiments/selected_models.json')
    parser.add_argument('--split', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/evaluation')
    args = parser.parse_args()
    run(args.features, args.selection, args.output_dir, args.split)


if __name__ == '__main__':
    main()
