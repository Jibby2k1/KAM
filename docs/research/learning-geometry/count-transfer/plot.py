"""Regenerate the journal comparison from the released paired tests."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root = Path(__file__).resolve().parent
with (root / 'confirmation-tests.csv').open() as f:
    data = {r['contrast']: [1000 * float(r[k]) for k in ('mean', 'low', 'high')]
            for r in csv.DictReader(f) if r['unit'] == 'journals'}
colors = ['#116965','#ab4b24']
ink = '#172e47'
fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
fig.subplots_adjust(left=.15, bottom=.23, right=.97, top=.73, wspace=.58)
fig.text(.04,.9,'What still helps on new journals?', fontsize=22, color=ink, weight='bold')
fig.text(.04,.825,'Savings in millinats per next token   /   Positive favors the intervention   /   Scales differ',fontsize=12,color=ink)
fig.legend([Line2D([],[],marker=m,color=c,lw=0,markersize=9) for m,c in zip(['o','D'],colors)],
           ['Dot','Radial'],loc='upper right',bbox_to_anchor=(.98,.968),frameon=False,ncol=2,fontsize=12)
for ax, title, prefix, refs, labels in zip(axes,
        ['Add counts', 'Combine counts and geometry'], ['count_', 'both_'],
        [['base','unigram','uniform'],['count','point','last']],
        [['Base','Unigram mix','Uniform mix'],['Counts alone','Token + pos. mix','Token mix']]):
    ax.set_title(title,loc='left',pad=14,color=ink,fontsize=14,weight='bold')
    ax.axvline(0,color='#758698',lw=1.3)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e6ebed')
    ax.set_ylim(-.6,2.6)
    ax.set_yticks([2,1,0],labels)
    for i,ref in enumerate(refs):
        for j,model in enumerate(['dot','radial']):
            x,lo,hi=data[model+'_'+prefix+ref]
            y=2-i+.19-.38*j
            ax.plot([lo,hi],[y,y],color=colors[j],lw=2)
            ax.scatter(x,y,s=50,color=colors[j],marker=['o','D'][j],zorder=3)
            ax.annotate(f'{x:.2f}', (hi,y),xytext=(6,0),textcoords='offset points',va='center',color=colors[j],fontsize=10)
    left,right=ax.get_xlim()
    ax.set_xlim(left,right+.20*(right-left))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,labelcolor=ink,labelsize=11)
fig.text(.04,.095,'255 papers  •  38 journals  •  38,250 targets  •  16 paired starts per attention rule',color=ink,fontsize=11)
fig.text(.04,.045,'Bars show paired journal and start bootstrap intervals adjusted across 15 comparisons.',color=ink,fontsize=10)
fig.savefig(root/'transfer.png',dpi=180)
