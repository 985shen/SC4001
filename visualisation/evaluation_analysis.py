"""Figures for nine-checkpoint scores and fusion correction/failure analysis."""
import numpy as np
import matplotlib.pyplot as plt
from .style import save, MODEL_COLORS
from src.common import CLASS_NAMES


def generate(output, summary, changes, groups):
    order = ['audio', 'text', 'fusion']
    models = {r['model']: r for r in summary['models']}
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.bar(range(3), [models[m]['macro_f1_mean'] for m in order],
           yerr=[models[m]['macro_f1_sample_std'] for m in order],
           color=[MODEL_COLORS[m] for m in order], capsize=4, width=.55)
    ax.set_xticks(range(3), ['Audio-only', 'Text-only', 'Audio–text fusion'])
    ax.set(ylabel='Test macro-F1', ylim=(0, 1), title='Mean ± sample SD across three seeds')
    fig.tight_layout()
    files = save(fig, output, 'supplementary_test_comparison')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, baseline in zip(axes, ['audio', 'text']):
        for offset, key, label, color in [(-.18, 'corrections', 'Corrections', MODEL_COLORS['fusion']),
                                         (.18, 'regressions', 'Regressions', MODEL_COLORS['text'])]:
            data = np.array([[int(r[key]) for r in changes
                              if r['baseline'] == baseline and r['emotion'] == name]
                             for name in CLASS_NAMES])
            ax.bar(np.arange(5)+offset, data.mean(1), yerr=data.std(1, ddof=1),
                   width=.34, color=color, capsize=3, label=label)
        ax.set_xticks(range(5), [n.title() for n in CLASS_NAMES], rotation=30, ha='right')
        ax.set_title(f'Fusion versus {baseline}-only')
        ax.set_xlabel('True emotion')
    axes[0].set_ylabel('Utterances: mean ± sample SD')
    axes[1].legend(frameon=False)
    fig.tight_layout()
    files += save(fig, output, 'fig_08_corrections_regressions')

    fig, ax = plt.subplots(figsize=(7.5, 4))
    categories = [(True, True), (True, False), (False, True), (False, False)]
    for i, (audio, text) in enumerate(categories):
        rows = [r for r in groups if str(r['audio_correct']) == str(audio)
                and str(r['text_correct']) == str(text)]
        values = [float(r['fusion_accuracy']) for r in rows if r['fusion_accuracy'] not in ('', None)]
        counts = [int(r['count']) for r in rows]
        if values:
            ax.bar(i, np.mean(values), color=MODEL_COLORS['fusion'], alpha=.75)
            ax.scatter([i]*len(values), values, color='black', s=22, zorder=3)
        ax.text(i, 1.03, f'Mean n={np.mean(counts):.1f}', ha='center', fontsize=9)
    ax.set_xticks(range(4), ['Both correct', 'Audio correct\nText wrong',
                             'Audio wrong\nText correct', 'Both wrong'])
    ax.set(ylabel='Fusion accuracy within group', ylim=(0, 1.14),
           title='Groups defined by unimodal correctness for each seed')
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.text(.5, -.23, 'Bars: mean conditional accuracy; dots: individual seeds.',
            transform=ax.transAxes, ha='center', fontsize=9)
    fig.subplots_adjust(left=.1, right=.98, bottom=.25, top=.87)
    files += save(fig, output, 'fig_09_complementarity')
    # The overall comparison is supplementary, not Figure 7 in the report.
    for extension in ('png', 'pdf'):
        (output / f'fig_07_test_comparison.{extension}').unlink(missing_ok=True)
    return files
