import csv,numpy as np
from matplotlib import pyplot as plt
rows=list(csv.DictReader(open('gates.csv')))
traj=list(csv.DictReader(open('trajectory.csv')))
colors=['#067667','#294d89','#d28735','#984976']
ink='#162c42'
f,axes=plt.subplots(1,3,figsize=(13,6.4),facecolor='#faf9f5')
f.subplots_adjust(left=.066,right=.976,top=.72,bottom=.215,wspace=.4)
f.text(.046,.901,'What carries over when two models learn separately?',fontsize=20,color=ink,weight='bold')
f.text(.046,.835,'Left   ·   Where the squared weight magnitude comes from                       Right   ·   Savings over turning off the correction',fontsize=11,color=ink)
ax=axes[0]
s=[1,8,32,128,512]
v=np.array([[sum(float(r[k]) for r in traj if int(r['step'])==t) for t in s] for k in ['common','backbone','order','interaction']])
v=v/v.sum(0)*100
h=np.zeros(5)
for a,c,l in zip(v,colors,['Common','Backbone','Order','Interaction']):
 ax.bar(range(5),a,bottom=h,color=c,label=l)
 h+=a
ax.set(xticks=range(5),xticklabels=s,ylim=(0,100),xlabel='Training step',ylabel='Share (%)',title='Learned weights')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,frameon=False,fontsize=9)
for ax,k,title in zip(axes[1:],['Z-Ab','Z-Bb'],['New order','New order + backbone']):
 ax.set(ylim=(-.6,3.6),yticks=[3,2,1,0],yticklabels=['Europe PMC','Kubernetes','Reuters','BillSum'],xlabel='Millinats per token',title=title)
 ax.tick_params(axis='y',length=0)
 ax.axvline(0,lw=1,color='#8497a5')
 for i,p in enumerate(['abstract','kube','wire','bill']):
  for j,r in enumerate(t for t in rows if t['panel']==p and t['test']==k):
   y=3-i+.27-.18*j
   color={'0':'#77899c','1':'#067667','-1':'#bf522d'}[r['sign']]
   ax.plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=2)
   ax.scatter(float(r['delta_mnat']),y,color=color,zorder=4,s=24)
for ax in axes:
 ax.set_facecolor('none')
 ax.spines[['top','right','left']].set_visible(False)
 ax.title.set_weight('bold')
lim=max(abs(t) for ax in axes[1:] for t in ax.get_xlim())
for ax in axes[1:]:ax.set_xlim(-lim,lim)
f.text(.40,.09,'Green means borrowing helped, orange means it hurt, gray is inconclusive.',size=10)
f.text(.40,.048,'Top down in each group   ·   random, centered random, diagonal, centered diagonal.',size=9.5)
f.savefig('readout-factor.png',dpi=150)
