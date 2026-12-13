from pathlib import Path
import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
rows={}
for study in ['online','external']:
 with (root/(study+'-tests.csv')).open() as f:
  for r in csv.DictReader(f):
   if r['metric']=='nll' and '-' not in r['panel']:
    rows[r['panel'],r['test'],r['arch']]=r
assert len(rows)==24
fig,axs=plt.subplots(1,3,figsize=(12.5,5.5),sharey=True,gridspec_kw={'width_ratios':[1.3,1,1]})
fig.subplots_adjust(left=.12,right=.97,top=.73,bottom=.24,wspace=.19)
colors=['#126a69','#9e421d']
for ax,t,title,lim in zip(axs,['ordinary','reverse','constant'],['Against ordinary training','Against reversed timing','Against constant scaling'],[(-26,126),(-6,54),(-18,23)]):
 ax.axvline(0,color='#586777',lw=1,ls=':')
 for i,p in enumerate(['manuals','projects','books','articles']):
  for j,a in enumerate(['dot','radial']):
   r=rows[p,t,a]
   l,n,h=[float(r[k])*1000 for k in ['lo','estimate','hi']]
   c=colors[j];y=-i+.17-j*.34
   ax.plot([l,h],[y,y],color=c,lw=2);ax.plot(n,y,'o',color=c,mfc=c if int(r['sign']) else 'white',ms=7)
   ax.annotate(f'{n:+.1f}',(h,y),xytext=(4,0),textcoords='offset points',va='center',fontsize=9)
 ax.axhline(-1.5,color='#d9d6d0',lw=1)
 ax.set(ylim=(-3.57,.54),xlim=lim,yticks=[0,-1,-2,-3],yticklabels=['Manuals','Projects','Books','Abstracts'],title=title)
 ax.spines[['top','right','left']].set_visible(False);ax.tick_params(length=0,pad=6)
fig.text(.04,.91,'The schedule beat reversed timing on all four panels',weight='bold',fontsize=17)
fig.text(.04,.82,'Right of zero favors the decaying schedule. Each column has its own scale. Books and abstracts were held out.',fontsize=11)
fig.text(.5,.12,'Loss saved per token in millinats. Open circles mark unresolved signs. Each study adjusted for 54 comparisons.',ha='center',fontsize=10)
fig.legend([Line2D([],[],marker='o',color=c) for c in colors],['Dot','Radial'],loc='lower center',ncol=2,frameon=False)
fig.savefig(root/'transfer.png',dpi=160)
