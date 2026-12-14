"""Plot observed perplexities and a paired decomposition of replacing output parameters."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
def data(name):
 with (root/('factor-'+name+'.csv')).open() as f:return list(csv.DictReader(f))
ink='#152c46'
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.9))
fig.subplots_adjust(top=.73,left=.16,right=.96,bottom=.23,wspace=.62)
fig.text(.035,.904,'What did the hybrid actually buy?',size=21,color=ink,weight='bold')
fig.text(.035,.828,'256 development papers   /   16 paired starts   /   Both attention rules tell a similar story',size=12,color=ink)
ax.set_title('Perplexity   ·   lower is better',loc='left',color=ink,pad=13,fontsize=13)
bx.set_title('Credit on the hard-trained body',loc='left',color=ink,pad=13,fontsize=13)
for i,(m,c,mk) in enumerate([('dot','#087365','o'),('radial','#b34a26','D')]):
 scores={int(r['index']):float(r['ppl']) for r in data('scores') if r['model']==m}
 y=np.arange(3,-1,-1)+.13-.26*i
 xs=[scores[j] for j in (0,31,15,32)]
 ax.scatter(xs,y,color=c,marker=mk,s=45,label=m.capitalize())
 for a,b in zip(xs,y):ax.annotate(f'{a:.1f}',(a,b),xytext=(7,0),textcoords='offset points',va='center',color=c,fontsize=10)
 z=[float(r['credit_H'])*1000 for r in data('credits') if r['model']==m]
 bx.barh(y,z,height=.19,color=c)
 for a,b in zip(z,y):bx.text(a+1 if a>=0 else a-1,b,f'{a:+.1f}',ha='left' if a>=0 else 'right',va='center',color=c,fontsize=10)
ax.set_yticks([3,2,1,0],['Hard labels','Unigram','Hybrid','Scaled hard'])
bx.set_yticks([3,2,1,0],['Norm scale','Norm offset','Output matrix','Output bias'])
ax.set_xlim(157,180);bx.set_xlim(-11,48)
bx.axvline(0,lw=1,color='#a4acb7')
bx.set_xlabel('Savings in millinats per prediction',color=ink)
ax.legend(loc='lower right',frameon=False)
for a in [ax,bx]:
 a.spines[:].set_visible(False)
 a.tick_params(length=0,labelcolor=ink,pad=8)
 a.grid(axis='x',color='#e2e8ed')
 a.set_axisbelow(True)
 a.set_ylim(-.45,3.45)
fig.text(.035,.085,'Left   Matching confidence used training prefixes and the hybrid as a teacher. Scaling preserves token order.',color=ink,size=10)
fig.text(.035,.043,'Right   Mean change across 24 replacement orders. These four changes add to the hybrid gain over hard labels.',color=ink,size=10)
fig.savefig(root/'confidence.png',dpi=175)
