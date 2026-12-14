import csv
from pathlib import Path
import matplotlib.pyplot as plt

def read(n):return list(csv.DictReader(Path(n+'.csv').open()))
t=read('residual-tests')
s=read('residual-scores')
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.3))
ink='#162d45'
fig.subplots_adjust(top=.73,left=.115,right=.975,bottom=.21,wspace=.43)
fig.text(.035,.91,'Protecting familiar tokens works. The gain depends on the source.',fontsize=18,color=ink,weight='bold')
fig.text(.035,.84,'Savings in millinats per target    /    Positive favors the conditional readout    /    16 paired starts',fontsize=12,color=ink)
for ax,title,labels in [(a,'Against matched readouts',['News · O','News · W','Bills · O','Bills · W']),(b,'Against the original model',['News','Bills','Books','Abstracts'])]:
 ax.set_title(title,loc='left',pad=13,fontsize=13,color=ink,weight='bold')
 ax.spines[:].set_visible(False)
 ax.axvline(0,color=ink,lw=1)
 ax.grid(axis='x',alpha=.2)
 ax.set_yticks(range(4),labels)
 ax.set_ylim(3.5,-.5)
 ax.tick_params(length=0,pad=6,labelcolor=ink)
for m,d,c in [('dot',-.15,'#167e87'),('radial',.15,'#b24a23')]:
 for i,src in enumerate(['wire','bill','books','articles']):
  def loss(h):return next(float(r['nll']) for r in s if (r['source'],r['model'],r['arm'])==(src,m,h))
  v=1000*(loss('base')-loss('C'))
  b.plot([0,v],[i+d]*2,lw=3,c=c)
  b.scatter(v,i+d,c=c,zorder=3,label=m if i==0 else None)
  b.text(v+1.3,i+d,bbox=dict(facecolor='white',edgecolor='none',pad=1),s=f'{v:+.2f}',va='center',fontsize=10,color=c)
  if i>1:continue
  for j,h in enumerate(['O-C','W-C']):
   r=next(r for r in t if (r['source'],r['model'],r['contrast'])==(src,m,h))
   x,l,u=[1000*float(r[k]) for k in ('mean','low','high')]
   a.errorbar(x,2*i+j+d,xerr=[[x-l],[u-x]],fmt='o',capsize=4,c=c,lw=2)
b.set_xlim(-46,12)
b.legend(frameon=False,loc='upper left',ncol=2)
fig.text(.035,.056,'Left   Adjusted intervals for ordinary (O) and reweighted (W) controls.     Right   Descriptive means on previously examined documents.',fontsize=10,color=ink)
fig.savefig('outcomes.png',dpi=180)
