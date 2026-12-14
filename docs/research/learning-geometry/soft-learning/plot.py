from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
def read(filename):
 with (root/(filename+'.csv')).open() as f:return list(csv.DictReader(f))
g=read('path-geometry')
scores=read('path-tests')
ink='#173049'
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1,1.13]})
fig.subplots_adjust(top=.72,left=.07,right=.97,bottom=.23,wspace=.60)
fig.text(.035,.90,'The model learned a pattern. Where did the gain go?',weight='bold',color=ink,size=20)
fig.text(.035,.824,'Transition labels versus token frequencies   /   256 development papers   /   16 paired starts',size=12,color=ink)
ax.set_title('Change in log odds explained',loc='left',size=14,color=ink,pad=12)
bx.set_title('Savings at step 512',loc='left',size=14,color=ink,pad=12)
for j,(m,c,sym) in enumerate([('dot','#087365','o'),('radial','#b34a26','D')]):
 for k in ['aligned','shuffled']:
  r=[v for v in g if v['model']==m and v['metric']=='fraction_'+k]
  x=[int(z['updates']) for z in r]
  y,l,h=[np.array([float(z[field])*100 for z in r]) for field in ['mean','point_low','point_high']]
  ax.plot(x,y,color=c,marker=sym,ms=6 if k=='aligned' else 3,ls='-' if k=='aligned' else '--',lw=2,label=m.capitalize() if k=='aligned' else None)
  ax.fill_between(x,l,h,color=c,alpha=.14)
 for i,k in enumerate(['eligible_mass','eligible_conditional','familiar','total']):
  r=next(z for z in scores if z['model']==m and z['contrast']=='G_minus_S_'+k)
  y=3-i+.14-.28*j
  v,l,h=[float(r[key])*1000 for key in ['mean','low','high']]
  bx.plot([l,h],[y,y],color=c,lw=2)
  bx.scatter(v,y,marker=sym,color=c,zorder=3,s=45)
ax.legend(loc='upper left',frameon=False)
ax.text(176,.48,'Reassigned rows',color=ink,size=10)
ax.set_xticks([32,128,256,512]);ax.set_xlabel('Training updates',color=ink)
ax.set_yticks(range(0,10,2),[str(i)+'%' for i in range(0,10,2)])
ax.set_ylim(-.4,9)
bx.set_ylim(-.5,3.5)
bx.set_yticks([3,2,1,0],['New token mass','Choice if new','Familiar targets','Total'])
bx.axvline(0,lw=1,color='#8495a6')
bx.set_xlabel('Millinats per target    /    Positive helps',color=ink)
for a in ax,bx:
 a.spines[:].set_visible(False)
 a.tick_params(length=0,labelcolor=ink,pad=6)
 a.grid(axis='x' if a is bx else 'y',color='#e2e8ed')
 a.set_axisbelow(True)
fig.text(.035,.078,'Left   One fitted direction on separate prefixes, with pointwise 95% bands. At initialization the fraction is undefined.',color=ink,size=10)
fig.text(.035,.037,'Right   Paired intervals adjusted across 24 tests. The three contributions add to the total for each rule.',color=ink,size=10)
fig.savefig(root/'learning.png',dpi=175)
