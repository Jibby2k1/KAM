import numpy as np, csv
import matplotlib.pyplot as plt
data=list(csv.DictReader(open('gates.csv')))
names=['abstract','kube','wire','bill']
fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.9),gridspec_kw={'width_ratios':[1.45,1]})
def effect(h,c,r):
 rows=[next(d for d in data if (d['panel'],d['arm'],d['candidate'],d['baseline'])==(s,h,c,r)) for s in names]
 return np.array([[float(d[k])*1000 for d in rows] for k in ['gain','low','high']])
y=np.arange(4)[::-1]
for h,name,o,c in [('D','Dot',.11,'#155b75'),('O','Paired query',-.11,'#bc501e')]:
 m,l,u=effect(h,'T1','A0')
 a.errorbar(m,y+o,xerr=[m-l,u-m],fmt='o',color=c,capsize=4,label=name)
a.axvline(0,color='#939fa5',lw=1)
a.set_yticks(y,['Europe PMC','Kubernetes','Reuters','BillSum'])
a.set_title('Combined change vs ordinary training',loc='left',fontsize=12)
a.legend(frameon=False,loc='upper right')
for idx,(c,r,col,lab) in enumerate([('A1','A0','#7666a3','Add specialist'),('T1','A1','#107769','Then mask repeats')]):
 m=effect('D',c,r)[0]
 b.barh(y+.17-.34*idx,m,color=col,height=.29,label=lab)
 for i,t in enumerate(m):b.text(max(t,0)+1,y[i]+.17-.34*idx,f'{t:+.1f}',va='center',fontsize=9)
b.set_xlim(-4,62);b.set_yticks(y,['PMC','Kube','Reuters','BillSum'])
b.legend(frameon=False,loc='upper right')
b.axvline(0,color='#9ba5ab',lw=1);b.set_title('Where dot gained or lost',loc='left',fontsize=12)
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0)
 ax.set_xlabel('Millinats saved per token')
 ax.set_ylim(-.5,3.6)
fig.suptitle('A specialist pays off differently across sources',fontsize=16,fontweight='bold')
fig.text(.5,.03,'16 starts  ·  simultaneous 95% intervals at left  ·  positive values mean lower loss',ha='center')
fig.subplots_adjust(top=.8,bottom=.19,wspace=.30,left=.105,right=.985)
fig.savefig('specialist.png',dpi=130)
