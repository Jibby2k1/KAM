from pathlib import Path
import json,csv
import numpy as np
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('paired.csv')))
points=[]
for a in rows:
 points.append([a['panel'],a['metric'],a['arm'],int(a['step']),int(a['seed'])-49200,int(a['order']),1000*float(a['dot_shift']),1000*float(a['radial_shift'])])
assert len(points)==1344
Path('shuffle-lab.html').write_text(Path('lab.in').read_text().replace('DATA_HERE',json.dumps(points,separators=(',',':'))))
ink='#143044'
fig,axs=plt.subplots(1,2,figsize=(12,6.6))
fig.subplots_adjust(left=.09,right=.97,top=.755,bottom=.235,wspace=.24)
fig.text(.055,.91,'Which shuffles change the comparison?',color=ink,fontsize=21,weight='bold')
fig.text(.055,.845,'Final loss change from the original order, in millinats per token. Each mark pairs two training runs.',color=ink,fontsize=12)
for ax,panel,title in zip(axs,['grants','meetings'],['Grant objectives','City meetings']):
 pts=[p for p in points if p[0]==panel and p[1]=='cal' and p[3]==2048]
 lim=max(abs(c) for p in pts for c in p[-2:])*1.12 or 1
 ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal')
 ax.plot([-lim,lim],[-lim,lim],'--',color='#677d87',lw=1)
 ax.axvline(0,color='#ccd6d5',lw=.9);ax.axhline(0,color='#ccd6d5',lw=.9)
 for arm,c,m,label in [('E','#087b70','o','Early shuffle'),('L','#b4491e','^','Late shuffle')]:
  z=np.array([p[-2:] for p in pts if p[2]==arm])
  ax.scatter(*z.T,c=c,s=48,marker=m,edgecolors='white',linewidths=.55,alpha=.88,label=label)
 ax.set_title(title,loc='left',color=ink,weight='bold')
 ax.set_xlabel('Dot loss change',color=ink)
 ax.set_ylabel('Radial loss change',color=ink)
 ax.spines[:].set_visible(False)
 ax.tick_params(colors=ink,length=0,pad=5)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.083),frameon=False,fontsize=11)
fig.text(.5,.043,'On the dashed line both models change equally. Scales are fitted separately for each panel.',color=ink,ha='center',fontsize=11)
fig.savefig('split.png',dpi=160)
