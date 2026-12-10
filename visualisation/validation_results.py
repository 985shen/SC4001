"""Display seed-level validation performance and sample standard deviations."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
try:
    from .data import MODELS, MODEL_NAMES, SEEDS
    from .style import save, MODEL_COLORS
except ImportError:
    from data import MODELS, MODEL_NAMES, SEEDS
    from style import save, MODEL_COLORS


def generate(root, output, runs):
    fig, axes = plt.subplots(1,2,figsize=(6.6,3.15),sharey=True)
    for ax, metric, title in zip(axes, ['macro_f1','accuracy'], ['Macro-F1','Accuracy']):
        for i, model in enumerate(MODELS):
            values = np.array([item[metric] for item in runs[model]])
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt='D',
                        color=MODEL_COLORS[model], markersize=5, capsize=5, zorder=3)
            for j, (value, marker) in enumerate(zip(values, ['o','s','^'])):
                ax.plot(i+[-.16,0,.16][j], value, marker=marker, markersize=5,
                        markerfacecolor='white', markeredgecolor=MODEL_COLORS[model], linestyle='none',zorder=4)
        ax.set_title(title)
        ax.set_xticks(range(3), ['Audio','Text','Fusion'])
        ax.set(xlim=(-.5,2.5),ylim=(.35,.70))
    axes[0].set_ylabel('Validation score')
    legend = [Line2D([],[],marker=marker,color='black',linestyle='none',markerfacecolor='white',
                     label=f'Seed {seed}') for marker,seed in zip(['o','s','^'],SEEDS)]
    legend.append(Line2D([],[],marker='D',color='black',linestyle='none',label='Mean ± SD'))
    fig.legend(handles=legend,loc='lower center',ncol=4,frameon=False,handlelength=1,columnspacing=.9)
    fig.subplots_adjust(left=.11,right=.99,bottom=.24,top=.9,wspace=.2)
    return save(fig,output,'supplementary_validation_results')
