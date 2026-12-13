from pathlib import Path
import numpy as np,csv,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
base=Path('../xpieceprefixgate-v1')
fig,axes=plt.subplots(1,2,figsize=(12,6),sharex=True,sharey=True)
fig.subplots_adjust(left=.32,right=.975,top=.73,bottom=.23,wspace=.06)
dark='#1a3046';colors=['#096b63','#a63b17']
fig.text(.045,.91,'Can the prefix tell us which predictor to trust?',color=dark,size=21,weight='bold')
fig.text(.045,.84,'Loss saved by the second choice in each row   /   millinats per target   /   right of zero favors the second choice',color=dark,size=12)
pairs=['scalar-ordinary','ordinarySham-ordinary','ordinary-direct','rolled-direct','ordinary-fixedDirect','directSham-direct']
titles=['Single weight → prefix gate','Shifted features → prefix gate','Ordinary → anchored training','Shifted training → anchored training','Ordinary gate → anchored 50/50','Anchored sham → anchored gate']
for ax,p in zip(axes,['rfc','cordis']):
 tests={r['contrast']:r for r in csv.DictReader(open(base/(p+'_tests.csv'))) if r['metric']=='cal'}
 scores={(r['arch'],r['variant']):float(r['cal']) for r in csv.DictReader(open(base/(p+'_scores.csv')))}
 ax.axvline(0,color=dark,lw=1)
 for i,pair in enumerate(pairs):
  for j,a in enumerate(['dot','radial']):
   row=tests[a+'-'+pair]
   y=5-i+.12-j*.24
   s,e=pair.split('-')
   v,l,h=[float(row[k])*1000 for k in ['estimate','lo','hi']]
   assert abs(v-1000*(scores[a,s]-scores[a,e]))<1e-8
   ax.plot([l,h],[y,y],color=colors[j],lw=2)
   ax.scatter(v,y,s=38,color=colors[j],label=(a if i==0 else None))
 ax.set_yticks(range(5,-1,-1),titles)
 ax.set_title(p.upper(),color=dark,weight='bold',pad=10)
 ax.set_ylim(-.5,5.5)
 ax.spines[:].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=8,labelcolor=dark)
for ax in axes:ax.set_xticks(ax.get_xticks()[1:-1])
axes[0].legend(loc='upper center',bbox_to_anchor=(1,-.10),frameon=False,ncol=2)
fig.text(.045,.05,'Each panel has 1,024 works. Intervals adjust for 72 contrasts. Training comparisons use identical gate classes unless marked 50/50.',color=dark,size=10)
fig.savefig('prefix.png',dpi=150)
