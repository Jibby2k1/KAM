import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
from matplotlib.lines import Line2D
data={(r['panel'],r['contrast']):[float(r[x])*1000 for x in ['estimate','lo','hi']] for r in csv.DictReader(open('tests.csv')) if r['metric']=='cal'}
fig,axs=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
fig.subplots_adjust(left=.19,right=.97,top=.71,bottom=.26,wspace=.21)
colors=['#006e68','#b74d28','#455e90']
for ax,d,title in zip(axs,['blend','neural'],['Network + count model','Network alone']):
 ax.axvline(0,color='#152e42',lw=1)
 for i,(p,a) in enumerate([('rfc','dot'),('rfc','radial'),('cordis','dot'),('cordis','radial')]):
  for j,c in enumerate(['ordinary','unigram','shuffled']):
   x,l,h=data[p,f'{a}-{d}-{c}-full'];y=3-i+.22*(1-j)
   ax.plot([l,h],[y,y],color=colors[j],lw=1.8)
   ax.scatter(x,y,c=colors[j],s=34,zorder=3)
 ax.set_yticks(range(4),['CORDIS  /  radial','CORDIS  /  dot','RFC  /  radial','RFC  /  dot'])
 ax.set_title(title,fontsize=14,pad=12)
 ax.set_xlim(-43,43);ax.set_xticks([-40,-20,0,20,40]);ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=8)
 ax.grid(axis='x',alpha=.12)
fig.text(.045,.9,'Compared with ordinary training, the benefit depends on counts',size=18,weight='bold',color='#152e42')
fig.text(.045,.816,'Loss saved by training with matched context, in millinats per token. Right of zero favors matched context.',size=12)
fig.legend([Line2D([],[],marker='o',color=c) for c in colors],['vs ordinary training','vs frequency only','vs shuffled context'],loc='lower center',bbox_to_anchor=(.5,.095),ncol=3,frameon=False)
fig.text(.045,.05,'Six starts × four orders. Intervals adjust for 120 tests. Both panels were previously examined. Each blend uses the same count model.',size=10)
fig.savefig('context.png',dpi=165)
