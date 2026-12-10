"""Compare proportions rather than unequal split sizes."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
try:
    from .data import class_names, split_rows
    from .style import save, TRAIN_COLOR, VALIDATION_COLOR, TEST_COLOR
except ImportError:
    from data import class_names, split_rows
    from style import save, TRAIN_COLOR, VALIDATION_COLOR, TEST_COLOR


def generate(root, output):
    names = class_names(root)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    x = np.arange(len(names))
    for index, (split, label, color) in enumerate([
            ('train', 'Training', TRAIN_COLOR), ('validation', 'Validation', VALIDATION_COLOR),
            ('test', 'Test', TEST_COLOR)]):
        rows = split_rows(root, split)
        count = np.bincount([int(row['label']) for row in rows], minlength=len(names))
        ax.bar(x + (index-1)*.25, count/len(rows), width=.23, facecolor=color,
               edgecolor=color, label=f'{label} (n={len(rows):,})')
    ax.set_xticks(x, [name.title() for name in names])
    ax.set_ylabel('Share of split')
    ax.set_ylim(0,.42)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc='upper center', bbox_to_anchor=(.5,1.22), ncol=3, frameon=False,
              handlelength=1.4, columnspacing=1)
    fig.subplots_adjust(left=.1, right=.99, bottom=.17, top=.78)
    return save(fig, output, 'fig_04_class_distribution')
