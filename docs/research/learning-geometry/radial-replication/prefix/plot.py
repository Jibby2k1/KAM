import matplotlib.pyplot as plt
import csv
import numpy as np
with open('positions.csv') as f:
    a=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
fig.subplots_adjust(left=.10,bottom=.25,right=.965,top=.72,wspace=.13)
ink='#142f40'
fig.text(.04,.90,'What changes when we replace earlier words?',weight='bold',fontsize=20,color=ink)
fig.text(.04,.81,'The last nine inputs and the next token stay fixed. Positive values mean the original text helped.',color=ink,fontsize=12)
for ax,panel in zip(axes,['grants','meetings']):
    ax.axhline(0,color='#688089',lw=1,ls='--')
    for arch,color,marker in [('dot','#275d98','o'),('radial','#b54c1a','D')]:
        def series(c):
            return np.array([float(r['cal']) for r in a if r['panel']==panel and r['arch']==arch and r['condition']==c])
        delta=lambda c: 1000*(series(c)-series('original'))
        x=np.arange(1,142,20)
        ax.vlines(x,delta('swap1'),delta('swap2'),lw=2,alpha=.45,color=color)
        ax.plot(x,delta('pooled'),color=color,marker=marker,label=arch.capitalize(),lw=2)
    ax.set_xticks(x)
    ax.set_xlabel('Number of replaced tokens',color=ink)
    ax.set_title('Grant objectives' if panel=='grants' else 'City meetings',weight='bold',color=ink)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#d9e1e2',lw=.7)
    ax.tick_params(colors=ink,length=0,pad=5)
axes[0].set_ylabel('Swap cost in millinats per target',color=ink)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.067),frameon=False)
fig.text(.5,.04,'Bars connect the two donor assignments. Prediction positions change across the horizontal axis.',ha='center',color=ink)
fig.savefig('split.png',dpi=170)
