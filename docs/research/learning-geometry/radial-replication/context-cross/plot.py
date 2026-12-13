import matplotlib.pyplot as plt
import numpy as np,csv
def read(name):return list(csv.DictReader(open(name+'.csv')))
rows=read('scores')
tests=read('tests')
ink='#143044'
fig,ax=plt.subplots(1,2,figsize=(12.5,6.4))
fig.subplots_adjust(left=.16,right=.97,top=.75,bottom=.27,wspace=.27)
fig.text(.055,.913,'What does the wider context buy?',color=ink,weight='bold',fontsize=21)
fig.text(.055,.834,'Calibrated perplexity   ·   Lower is better   ·   Each mark averages 24 fits before exponentiation',fontsize=12,color=ink)
for k,(panel,title) in enumerate([('grants','Grant objectives'),('meetings','City meetings')]):
 a=ax[k]
 y=np.arange(4)[::-1]
 def series(arch):
  return np.array([float(next(r['ppl'] for r in rows if r['panel']==panel and r['arch']==arch and r['condition']==c and r['predictor']=='standalone')) for c in ['full','local','cut','recal']])
 d,r=series('dot'),series('radial')
 a.hlines(y,d,r,color='#9fb5be',lw=3)
 for v,color,marker,label,dy in [(d,'#275d98','o','Dot',.19),(r,'#b54c1a','D','Radial',-.21)]:
  a.scatter(v,y,s=70,c=color,marker=marker,label=label,zorder=4,edgecolors='white')
  for x,b in zip(v,y):a.text(x,b+dy,f'{x:.2f}',color=color,ha='center',va='center',fontsize=10)
 a.set_title(title,loc='left',color=ink,weight='bold')
 a.set_yticks(y,['Full','Local retrain','Cut at test','Cut + recalibrate'] if k==0 else [])
 a.set_ylim(-.5,3.5)
 a.margins(x=.14)
 a.grid(axis='x',color='#d9e1e2',lw=.7)
 a.spines[:].set_visible(False)
 a.tick_params(colors=ink,length=0,pad=6)
fig.legend(*ax[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.105),frameon=False,fontsize=12)
fig.text(.5,.06,'Only the first two rows compare models trained with the same context they use at evaluation. Scales differ by panel.',ha='center',color=ink,fontsize=10)
fig.savefig('split.png',dpi=165)
