"""Plot all selected seeds."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
try:
    from .data import (MODELS, MODEL_NAMES, class_names, read_json, split_rows,
                       prediction_matrix, scores)
    from .style import save, MODEL_COLORS, CONFUSION_CMAP
except ImportError:
    from data import (MODELS, MODEL_NAMES, class_names, read_json, split_rows,
                      prediction_matrix, scores)
    from style import save, MODEL_COLORS, CONFUSION_CMAP

STEMS = ('fig_07_test_confusion_matrices', 'fig_06_test_per_class_f1')


def load_test_matrices(root,chosen,directory,selection_path):
    names=class_names(root)
    expected=split_rows(root,'test')
    jobs=[]
    for model in MODELS:
        for run in sorted(chosen['models'][model]['runs'], key=lambda item:item['seed']):
            path=directory/f"{model}_seed{run['seed']}_test.csv"
            jobs.append((model,run,path,path.with_suffix('.metadata.json')))
    missing=[str(path) for _,_,csv,metadata in jobs for path in [csv,metadata] if not path.is_file()]
    if missing:
        return None,missing
    matrices={model:[] for model in MODELS}
    for model,run,path,metadata in jobs:
        meta=read_json(metadata)
        expected_fields={'partition':'test','model_type':model,'seed':run['seed'],
                         'rows':len(expected),'feature_fingerprint':chosen['feature_fingerprint'],
                         'split_sha256':chosen['split_sha256'],
                         'label_map':{name:i for i,name in enumerate(names)}}
        if any(meta.get(key)!=value for key,value in expected_fields.items()):
            raise ValueError(f'Test export metadata mismatch: {metadata}')
        checkpoint=(selection_path.parent/run['checkpoint']).parent
        # Identity is also checked against the selected checkpoint epoch.
        if meta.get('epoch') != read_json(checkpoint/'summary.json')['best_epoch']:
            raise ValueError(f'Test export checkpoint epoch mismatch: {metadata}')
        matrices[model].append(prediction_matrix(path,expected,len(names)))
    return matrices,[]


def plot_confusion(output,matrices,names):
    fig,axes=plt.subplots(1,3,figsize=(6.6,3.4))
    fig.suptitle('Mean row-normalized test percentages across three seeds', y=.97, fontsize=10)
    # A common light-to-medium blue scale keeps black annotations readable.
    cmap=LinearSegmentedColormap.from_list('light_blues',plt.get_cmap(CONFUSION_CMAP)(np.linspace(0,.6,256)))
    for ax,model,title in zip(axes,MODELS,MODEL_NAMES):
        normalized=[np.divide(m,m.sum(axis=1,keepdims=True),out=np.zeros_like(m,dtype=float),
                              where=m.sum(axis=1,keepdims=True)!=0) for m in matrices[model]]
        mean=100*np.mean(normalized,axis=0)
        ax.imshow(mean,cmap=cmap,vmin=0,vmax=100)
        for row in range(len(names)):
            for col in range(len(names)):
                ax.text(col,row,f'{mean[row,col]:.0f}',ha='center',va='center',color='black')
        ax.set_title(title)
        short=[name.title() for name in names]
        ax.set_xticks(range(len(names)),short,rotation=60,ha='right')
        ax.set_yticks(range(len(names)),short if model=='audio' else ['']*len(names))
        ax.set_xlabel('Predicted emotion')
        ax.spines[['top','right']].set_visible(True)
    axes[0].set_ylabel('True emotion')
    fig.subplots_adjust(left=.12,right=.99,bottom=.32,top=.82,wspace=.17)
    return save(fig,output,STEMS[0])


def plot_f1(output,matrices,names):
    fig,ax=plt.subplots(figsize=(6.6,3.25))
    x=np.arange(len(names))
    lower, upper = 0.0, 1.0
    for index,(model,label,marker) in enumerate(zip(MODELS,MODEL_NAMES,['o','s','^'])):
        values=np.array([scores(matrix)[2] for matrix in matrices[model]])
        mean, deviation = values.mean(axis=0), values.std(axis=0,ddof=1)
        lower = min(lower, float(np.min(mean-deviation))-.02)
        upper = max(upper, float(np.max(mean+deviation))+.02)
        ax.errorbar(x+(index-1)*.18,mean,yerr=deviation,
                    fmt=marker,color=MODEL_COLORS[model],markerfacecolor='white',capsize=3,label=label)
    ax.set_xticks(x,[name.title() for name in names])
    ax.set(ylim=(lower,upper),ylabel='Test F1')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3,frameon=False,
              handlelength=1,columnspacing=1)
    fig.subplots_adjust(left=.1,right=.99,bottom=.17,top=.78)
    return save(fig,output,STEMS[1])


def generate(root,output,chosen,directory,selection_path):
    # Resolve selected summaries relative to the selection, as src.predict does.
    matrices,missing=load_test_matrices(root,chosen,directory,selection_path)
    if missing:
        for stem in STEMS:
            for extension in ('png','pdf'):
                (output/f'{stem}.{extension}').unlink(missing_ok=True)
        return [],{'status':'pending','reason':'Complete test predictions and metadata are required for all nine selected checkpoints.',
                   'missing_files':[str(path.relative_to(root)) if path.is_relative_to(root) else path.name
                                    for path in map(Path,missing)]}
    files=plot_confusion(output,matrices,class_names(root))
    files+=plot_f1(output,matrices,class_names(root))
    # Retire the filename used before the report's figure numbering was finalized.
    for extension in ('png', 'pdf'):
        (output / f'fig_05_test_confusion_matrices.{extension}').unlink(missing_ok=True)
    return files,{'status':'generated','seeds_per_model':3,'unique_test_utterances':len(split_rows(root,'test')),
                  'confusion_values':'Mean row-normalized percentage across seeds.',
                  'f1_error_bars':'Sample standard deviation across three seeds.'}
