import csv,numpy as np
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('metrics.csv')))+list(csv.DictReader(open('lag.csv')))
series=[('B','#506283','Baseline'),('F','#c36226','Input marker'),('T','#008276','Training only')]
ink='#182e42';bg='#fbfaf6'
def setup(ax):
 ax.set_facecolor(bg);ax.set_axisbelow(True);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,labelcolor=ink)
 ax.grid(axis='x',alpha=.19)
def at(m,s,a,h,j=2048):
 r,=[r for r in rows if (r['model'],r['source'],r['arm'],r['lag'],r['step'])==(m,s,a,str(h),str(j))]
 return r
pairs=[(m,s) for m in ('dot','radial') for s in ('XSum','arXiv')]
def title(fig,name,sub):
 fig.patch.set_facecolor(bg)
 fig.text(.055,.92,name,fontsize=17,color=ink,weight='bold')
 fig.text(.055,.864,sub,fontsize=10,color=ink)
 for i,(_,c,lab) in enumerate(series):fig.text(.135+i*.255,.06,'●  '+lab,color=c,fontsize=11,weight='bold')
fig,axes=plt.subplots(1,3,figsize=(13,5.8),dpi=155,gridspec_kw={'width_ratios':[1,1,.8]})
title(fig,'What changes when we erase the readable coordinate?', 'Immediate prediction after 2,048 updates. Positive loss means the edit hurt. Bars span descriptive 95% intervals over starts and document blocks.')
for i,ax in enumerate(axes):
 setup(ax)
 ax.set_title(['Removal cost','Cost beyond control','Matched targets'][i],loc='left',fontsize=13,weight='bold',color=ink,pad=12)
 ax.set_yticks([3,2,1,0],[m.title()+' · '+s if not i else '' for m,s in pairs])
 ax.set_ylim(-.55,3.55)
 ax.set_xlabel('Millinats per target' if i<2 else 'Coverage (%)',color=ink)
 if i<2:ax.axvline(0,c=ink,alpha=.5,lw=1)
 else:ax.set_xlim(0,101);ax.axvline(50,ls='--',c=ink,alpha=.55,lw=1)
 for j,(m,s) in enumerate(pairs):
  for k,(a,c,_) in enumerate(series):
   y=3-j+.225*(1-k)
   r=at(m,s,a,0)
   if i==2:ax.barh(y,100*float(r['coverage']),height=.132,color=c)
   else:
    v,l,u=[1000*float(r[p]) for p in [('remove','raw_lo','raw_hi'),('contrast','lo','hi')][i]]
    ax.plot([l,u],[y,y],color=c,linewidth=1.6)
    ax.scatter(v,y,s=35,facecolors=bg if i==1 and float(r['coverage'])<.5 else c,edgecolors=c,zorder=3)
fig.subplots_adjust(top=.74,bottom=.215,left=.15,right=.975,wspace=.21)
fig.savefig('effect.png')
fig,axes=plt.subplots(2,3,figsize=(12,7.3),dpi=150)
title(fig,'How the decoder responds as it learns','Each line averages the two article sources. Sensitivity compares the probe direction with random perpendicular directions. The last panel edits the earlier state.')
for i,m in enumerate(['dot','radial']):
 for k,ax in enumerate(axes[i]):
  setup(ax)
  if not i:ax.set_title(['Relative sensitivity','Immediate cost','One position later'][k],loc='left',weight='bold',color=ink,pad=10)
  ax.set_ylabel(('Dot' if i==0 else 'Radial')+'   /   '+('ratio' if k==0 else 'millinats'))
  ax.axhline(0 if k else 1,color=ink,alpha=.35,ls='--')
  if k==0:ax.set_yscale('log')
  for a,c,_ in series:
   v=[np.mean([float(at(m,s,a,int(k==2),j)['median_ratio' if k==0 else 'remove']) for s in ('XSum','arXiv')]) for j in (32,128,1024,2048)]
   ax.plot(range(4),np.array(v)*(1000 if k else 1),marker='o',color=c)
  ax.set_xticks(range(4),['32','128','1,024','2,048'])
  if i:ax.set_xlabel('Updates')
fig.subplots_adjust(top=.765,bottom=.18,left=.095,right=.97,wspace=.41,hspace=.29)
fig.savefig('paths.png')
