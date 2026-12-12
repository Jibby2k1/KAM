import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
data=json.loads((root/'scores.json').read_bytes())['panels']
p=data['32_diagnostic']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#acbac4','text.color':'#17374c','axes.titleweight':'bold'})
fig,axes=plt.subplots(1,3,figsize=(13,4.9))
fig.subplots_adjust(left=.14,right=.985,bottom=.25,top=.75,wspace=.33)
colors=['#167a77','#c46028','#223c64']
def point(ax,y,d,c,scale=1):
    m=d['mean']
    lo,hi=d['interval']
    ax.plot(np.array([lo,hi])*scale,[y,y],color=c,lw=2)
    ax.scatter(m*scale,y,color=c,s=35,zorder=3)
def setup(ax,title):
    ax.set_title(title,loc='left',pad=13)
    ax.axvline(0,color='#94a6ae',lw=.9)
    ax.grid(axis='x',alpha=.16)
    ax.tick_params(axis='y',length=0)
    ax.set_ylim(4.55,-.55)
keys=['constant','vary','top','first','centered']
labels=['Fixed shift','Prefix remainder','All four','First direction','First after centering']
for i,k in enumerate(keys):
    point(axes[0],i,p['energy'][k],colors[2],100)
    for j,op in enumerate(('add','restore')):
        point(axes[1],i+.19*(2*j-1),p['effects']['conditional'][op+'_'+k],colors[j])
axes[0].set_yticks(range(5),labels)
axes[1].set_yticks([])
axes[0].set_xlim(0,82)
setup(axes[0],'Share of hidden energy (%)')
setup(axes[1],'Within-group cost (mnats)')
for i,k in enumerate(['membership','fixed','affine','oracle','scale']):
    for j,role in enumerate(['diagnostic','apnic','datacite']):
        point(axes[2],i+(j-1)*.23,data['32_'+role]['arms'][k]['loss'],colors[j])
axes[2].set_yticks(range(5),['Member','− fixed','− affine','− oracle','Self × β'])
setup(axes[2],'Total cost vs self (mnats)')
fig.text(.03,.91,'The fixed shift carries most of the within-group cost',weight='bold',size=18)
fig.text(.03,.84,'After 32 updates   /   Web for the first two panels   /   Whiskers show paired 95% intervals across hosts or dates')
for ax,names in zip(axes[1:],[['Add','Restore'],['Web','APNIC','DataCite']]):
    for j,n in enumerate(names):ax.scatter([],[],color=colors[j],label=n)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=len(names),frameon=False,handletextpad=.2,columnspacing=.7)
fig.text(.03,.045,'Costs are per target. Positive values mean worse predictions. The first two panels use the self vocabulary map. β is a scalar fitted on masked prefixes.',size=9)
fig.savefig(root/'drift.png',dpi=165)
