import csv
import matplotlib.pyplot as plt
from pathlib import Path
tests=list(csv.DictReader(Path('budget-tests.csv').open()))
ink='#18344a'
fig,a=plt.subplots(figsize=(9,4.6))
fig.subplots_adjust(left=.235,right=.958,top=.75,bottom=.18)
fig.text(.04,.91,'What changed between passes two and four?',color=ink,weight='bold',size=18)
fig.text(.04,.827,'Contribution to the change in savings on abstracts, millinats per target',color=ink,size=11)
a.axvline(0,color=ink,lw=1)
for i,(m,c) in enumerate([('dot','#196e78'),('radial','#be511e')]):
 for j,k in enumerate(['base','history','rate','order']):
  r=next(x for x in tests if x['model']==m and x['contrast']==k)
  v,l,h=[1000*float(r[x]) for x in ('mean','low','high')]
  a.errorbar(v,3-j+.115-.23*i,xerr=[[v-l],[h-v]],fmt='o',color=c,label=m if j==0 else None,capsize=4)
a.set_yticks([3,2,1,0],['Base checkpoint','Readout history','Learning rate','Batch order'])
a.spines[:].set_visible(False)
a.tick_params(length=0,pad=7,labelcolor=ink)
a.margins(y=.14)
a.grid(axis='x',alpha=.18)
fig.legend(loc='lower right',frameon=False,ncol=2)
fig.text(.04,.038,'Negative values reduce the benefit of delayed fitting.',size=10,color=ink)
fig.savefig('factors.png',dpi=180)
