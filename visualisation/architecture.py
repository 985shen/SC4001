"""Draw the implemented fusion network with frozen and trained stages."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
try:
    from .data import read_json
    from .style import save
except ImportError:
    from data import read_json
    from style import save


def generate(root, output, chosen):
    dimensions = read_json(root / 'outputs/splits/data_audit.json')['dimensions']
    config = chosen['models']['fusion']['config']
    hidden = config['hidden_dim']
    dropout = config['dropout']
    fig, ax = plt.subplots(figsize=(6.6, 5.1))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis('off')

    def box(x, y, width, height, text, dashed=False):
        ax.add_patch(FancyBboxPatch((x-width/2, y-height/2), width, height,
                     boxstyle='square,pad=0.03', facecolor='white', edgecolor='black',
                     linestyle='--' if dashed else '-', linewidth=1))
        ax.text(x, y, text, ha='center', va='center', color='black')

    def arrow(start, end):
        ax.annotate('', xy=end, xytext=start,
                    arrowprops={'arrowstyle': '-|>', 'color': 'black', 'lw': 1})

    for x, modality, encoder in [(2.45, 'audio', 'Speech → Wav2Vec2'),
                                 (7.55, 'text', 'Transcript → DistilRoBERTa')]:
        dim = dimensions[modality]
        box(x, 9.25, 4.3, .9, encoder+'\nFrozen encoder', True)
        box(x, 7.9, 4.3, .8, f'Masked mean pooling\nCached embedding ({dim})', True)
        box(x, 6.55, 4.3, .8, 'Standardization\nTraining-only statistics', True)
        box(x, 5.2, 4.3, .8, f'Linear + ReLU\n{dim} → {hidden}')
        for top, bottom in [(8.8,8.3),(7.5,6.95),(6.15,5.6)]:
            arrow((x,top),(x,bottom))
        ax.plot([x,x,5], [4.8,4.4,4.4], color='black', lw=1)
    arrow((5,4.4),(5,4.05))
    box(5,3.65,4.6,.8,f'Concatenate\n{hidden} + {hidden} → {2*hidden}')
    arrow((5,3.25),(5,2.8))
    box(5,2.35,6.3,.9,f'Shared classifier\nLinear {2*hidden} → {hidden} + ReLU + Dropout ({dropout:g})')
    arrow((5,1.9),(5,1.5))
    box(5,1.1,6.3,.8,f'Linear {hidden} → 5 logits → Softmax at inference')
    ax.text(5,.25,'Dashed borders: fixed stages    Solid borders: fusion and classifier',
            ha='center', va='center')
    return save(fig, output, 'fig_03_architecture')
