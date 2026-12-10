"""Plot raw seed-42 histories without smoothing or extrapolating stopped runs."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
try:
    from .data import MODELS, MODEL_NAMES
    from .style import save, TRAIN_COLOR, VALIDATION_COLOR
except ImportError:
    from data import MODELS, MODEL_NAMES
    from style import save, TRAIN_COLOR, VALIDATION_COLOR


def generate(root,output,runs):
    fig,axes=plt.subplots(2,3,figsize=(6.6,4.5),sharex=True,sharey='row')
    selected=[next(item for item in runs[model] if item['run']['seed']==42) for model in MODELS]
    max_epoch=max(len(item['history']) for item in selected)
    max_loss=max(float(row[key]) for item in selected for row in item['history']
                 for key in ['train_loss','validation_loss'])
    for col,(name,item) in enumerate(zip(MODEL_NAMES,selected)):
        history=item['history']
        epoch=[int(row['epoch']) for row in history]
        best=item['summary']['best_epoch']
        axes[0,col].set_title(name+f'\nSelected epoch {best}')
        for row_index,metric in enumerate(['loss','macro_f1']):
            ax=axes[row_index,col]
            for split,style in [('train','-'),('validation','--')]:
                ax.plot(epoch,[float(row[f'{split}_{metric}']) for row in history],style,
                        color=TRAIN_COLOR if split=='train' else VALIDATION_COLOR)
            ax.axvline(best,color='black',linestyle=':',linewidth=1)
            ax.set_xlim(0,max_epoch+1)
            ax.set_ylim((0,max_loss*1.05) if metric=='loss' else (0,1))
            ax.set_xticks(list(range(0,max_epoch+1,10)))
        axes[1,col].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Unweighted CE')
    axes[1,0].set_ylabel('Macro-F1')
    fig.legend(handles=[Line2D([],[],color=c,linestyle=s,label=l) for s,l,c in
               [('-','Training',TRAIN_COLOR),('--','Validation',VALIDATION_COLOR),(':','Selected epoch','black')]],
               loc='lower center',ncol=3,frameon=False)
    fig.subplots_adjust(left=.1,right=.99,bottom=.18,top=.87,hspace=.24,wspace=.17)
    return save(fig,output,'fig_05_learning_curves')
