import numpy as np, matplotlib.pyplot as p,csv
from matplotlib.lines import Line2D
z=np.load('plane.npy')*100
rows=list(csv.DictReader(open('summary.csv')))
ink='#132943';blue='#2762b4';red='#b44122'
colors=['#026680','#b54130','#835bb0','#9a700d']
p.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#97a7b7'})
fig,axs=p.subplots(2,2,figsize=(12,7.4))
fig.subplots_adjust(left=.08,right=.965,bottom=.15,top=.79,hspace=.53,wspace=.19)
fig.text(.055,.927,'When does the order of training examples leave a trace?',size=20,weight='bold')
fig.text(.055,.875,'Each line pools six initializations. Faint dots show individual starts. Only the differences among heads are measured.',size=11)
for l in (1,2):
 for j,k in enumerate(['shared_fraction','cosine']):
  ax=axs[l-1,j]
  ax.set_title('Layer %d   /   '%l+['Shared across four orders','Alignment with final order differences'][j],loc='left',size=12,weight='bold')
  ax.grid(axis='y',color='#e1e6ea');ax.set_axisbelow(True)
  for i,name in enumerate(['dot','radial']):
   subset=[r for r in rows if r['scorer']==name and int(r['layer'])==l]
   main=[r for r in subset if r['start']=='all']
   steps=[r['update'] for r in main]
   c=[blue,red][i]
   for r in subset:
    if r['start']!='all' and r[k]:ax.scatter(steps.index(r['update'])+.12*(i-.5),float(r[k]),color=c,alpha=.26,s=11,edgecolors='none')
   ax.plot(np.arange(7),[float(r[k]) if r[k] else np.nan for r in main],color=c,marker='o',ms=5,lw=2,label=name.title())
  ax.set_xticks(range(7),steps);ax.set_ylim((-.02,1.07) if not j else (-1.07,1.07))
  if j:ax.axhline(0,lw=.7,c=ink)
  else:ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
  if l==2:ax.set_xlabel('Training update')
axs[0,0].legend(loc='lower left',frameon=False,ncol=2)
fig.text(.065,.026,'Cosine is undefined before orders diverge. At the final checkpoint each pattern aligns with itself. Checkpoints are equally spaced here.',size=10)
fig.savefig('order.png',dpi=165)
for l in [0,1]:
 f,axes=p.subplots(2,6,figsize=(15,6.4))
 f.subplots_adjust(left=.063,right=.985,top=.78,bottom=.17,hspace=.32,wspace=.13)
 f.text(.045,.92,'Layer %d   /   Four training paths from each starting point'%(l+1),size=20,weight='bold')
 f.text(.045,.855,'Each axis compares heads within one fit. All panels use the same scale in percentage points. Numbers identify initializations.',size=12)
 lim=abs(z[:,:,:,:,l]).max()*1.1
 for i,s in np.ndindex(2,6):
  ax=axes[i,s];ax.set_aspect('equal');ax.set(xlim=(-lim,lim),ylim=(-lim,lim))
  ax.axhline(0,color='#d4dce3',lw=1);ax.axvline(0,color='#d4dce3',lw=1)
  for o,c in enumerate(colors):
   x,y=z[i,s,o,:,l].T
   ax.plot(x,y,color=c,lw=1.1,alpha=.77,marker='.',ms=3)
   ax.scatter(x[-1],y[-1],color=c,s=30,edgecolors='white',lw=.5,zorder=4)
  ax.scatter(x[0],y[0],color=ink,marker='x',s=48,zorder=5)
  if i==0:ax.set_title(str(50111+s))
  if s==0:ax.set_ylabel(['Dot','Radial'][i],weight='bold',size=13)
  else:ax.set_yticklabels([])
  ax.tick_params(labelsize=8)
 f.legend(handles=[Line2D([],[],color=c,marker='o',label='Order '+str(o)) for o,c in enumerate(colors)],ncol=4,loc='lower right',bbox_to_anchor=(.97,.03),frameon=False)
 f.text(.047,.067,'×  Initial     •  Final      Horizontal   (A − B) / √2       Vertical   (A + B − 2C) / √6',size=11)
 f.savefig('paths%d.png'%(l+1),dpi=155)
