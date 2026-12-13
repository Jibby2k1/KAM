import csv
import numpy as np
from matplotlib import pyplot as plt
rows=[r for r in csv.DictReader(open('geometry.csv')) if r['width']=='384' and r['training']=='ss' and r['step']=='2048']
assert len(rows)==192
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(left=.1,right=.97,bottom=.24,top=.68,wspace=.27)
fig.text(.045,.887,'More negative weights can still mean a smaller change',weight='bold',size=18,color='#16354a')
fig.text(.045,.79,'Width 384   /   Final checkpoint   /   Mean over both scorers, all starts and orders',size=11,color='#16354a')
for ax,key,title in zip(axes,('negative','distance'),('Fraction below zero','Mean change in head output')):
 for idx,(name,c) in enumerate([('local','#205f95'),('full','#b24914')]):
  for l in (1,2):
   group=[float(r[key]) for r in rows if r['context']==name and int(r['layer'])==l]
   assert len(group)==48
   v=np.mean(group)
   ax.barh(2-l+.16-.32*idx,v,.27,color=c,label=['Three positions','Full prefix'][idx] if l==1 else '')
   ax.text(v+.02,2-l+.16-.32*idx, f'{100*v:.1f}%' if key=='negative' else f'{v:.3f}',va='center',color=c,weight='bold')
 ax.set_xlim(0,1);ax.set_yticks([1,0],['Layer 1','Layer 2'])
 ax.set_title(title,pad=9,weight='bold',color='#16354a')
 ax.spines[:].set_visible(False);ax.tick_params(length=0);ax.set_xticks([])
axes[0].legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.04,-.03))
fig.text(.048,.045,'Change is the length of the difference between signed and clamped head outputs on identical inputs, before output projection.',size=9)
fig.savefig('magnitude.png',dpi=165)
