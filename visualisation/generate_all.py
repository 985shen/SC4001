"""Regenerate report figures from saved repository outputs."""
import argparse
import json
from pathlib import Path
try:
    from . import architecture, class_distribution, validation_results, learning_curves, evaluation_results
    from .data import selected_runs
    from .style import setup
except ImportError:
    import architecture, class_distribution, validation_results, learning_curves, evaluation_results
    from data import selected_runs
    from style import setup


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,help='Default: visualisation/figures')
    parser.add_argument('--test-predictions',type=Path,help='Default: outputs/test_predictions')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    output=(args.output_dir or root/'visualisation/figures').resolve()
    predictions=(args.test_predictions or root/'outputs/test_predictions').resolve()
    font=setup()
    selection_path,chosen,runs=selected_runs(root)
    files=[]
    files+=architecture.generate(root,output,chosen)
    files+=class_distribution.generate(root,output)
    files+=learning_curves.generate(root,output,runs)
    files+=validation_results.generate(root,output,runs)
    evaluation_files,status=evaluation_results.generate(root,output,chosen,predictions,selection_path)
    files+=evaluation_files
    # Remove only obsolete generated names after their replacements are saved.
    legacy_stems = ('fig_01_architecture', 'fig_02_class_distribution',
                    'fig_03_learning_curves', 'fig_04_validation_results',
                    'fig_05_test_confusion_matrices')
    for stem in legacy_stems:
        for suffix in ('png', 'pdf'):
            (output / f'{stem}.{suffix}').unlink(missing_ok=True)
    status={'font':font,'generated_files':files,'evaluation':status}
    (output/'generation_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    print(f'Generated {len(files)//2} figures (PNG and PDF) in {output}')
    print('Evaluation figures: '+status['evaluation']['status'])
    if status['evaluation']['status']=='pending':
        print(status['evaluation']['reason'])


if __name__=='__main__':
    main()
