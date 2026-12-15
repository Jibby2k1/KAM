import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import csv
from pathlib import Path
def read(k):return list(csv.DictReader(Path(k+'.csv').read_text().splitlines()))
names=['PMC','Kubernetes','Reuters','BillSum','Mathlib']
rows=read('old')+read('math')
post=read('old-trust')+read('math-trust')
ink='#20354e';teal='#04796f';orange='#b75129'
fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.7))
fig.subplots_adjust(left=.105,right=.96,wspace=.32,bottom=.22,top=.72)
fig.text(.045,.9,'How quickly can a model learn the local writing style?',weight='bold',color=ink,fontsize=17)
fig.text(.045,.819,'After each standalone space, predict whether the next token is another space.',color=ink,fontsize=11)
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=ink)
 ax.grid(axis='x' if ax==a else 'y',color='#dae2eb',lw=.7)
 ax.set_axisbelow(True)
a.set_title('Adaptive mixture vs training counts',loc='left',weight='bold',fontsize=11,color=ink,pad=9)
a.axvline(0,color=ink,lw=1)
a.set_yticks(range(5),names);a.set_ylim(4.5,-.5)
for j,name in enumerate(names):
 r,=[r for r in rows if r['source']==name and r['candidate']=='M' and r['baseline']=='F']
 x,l,h=[1000*float(r[k]) for k in ['gain','low','high']]
 a.errorbar(x,j,xerr=[[x-l],[h-x]],color=teal if x>0 else orange,fmt='o',capsize=3,lw=2)
a.set_xlabel('Millinats saved per token  ·  positive helps',fontsize=10,labelpad=9)
b.set_title('Weight given to local observations',loc='left',weight='bold',fontsize=11,color=ink,pad=9)
for name,c,marker in [('BillSum',orange,'o'),('Mathlib',teal,'s')]:
 r=[t for t in post if t['source']==name and int(t['opportunity'])<=12 and int(t['count'])>=50]
 b.plot([0]+[int(t['opportunity']) for t in r],[.5]+[float(t['mean_H_weight_after']) for t in r],color=c,marker=marker,ms=4,label=name,lw=2)
b.set_ylim(0,1);b.yaxis.set_major_formatter(PercentFormatter(1))
b.set_xlabel('Continuation decisions observed in the window',fontsize=10,labelpad=9)
b.legend(frameon=False,ncol=2,loc='best')
fig.text(.04,.035,'Adjusted 95% intervals within each study. Each point at right averages windows reaching that decision (at least 50).',fontsize=9,color=ink)
fig.savefig('adapt.png',dpi=160)
