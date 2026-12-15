import csv,numpy as np
from matplotlib import pyplot as plt
read=lambda k:list(csv.DictReader(open(k+'.csv')))
g=read('gates');c=read('geometry')
f,axes=plt.subplots(1,3,figsize=(13,6.6),facecolor='#faf9f5',gridspec_kw={'width_ratios':[.85,1.2,1.2]})
f.subplots_adjust(left=.122,right=.958,bottom=.23,top=.72,wspace=.23)
f.text(.04,.898,'What does changing confidence at each token buy?',fontsize=21,color='#102841',weight='bold')
f.text(.04,.827,'Compare the full length reset with its best confidence-only imitation at each position. Positive savings mean better predictions.',size=11)
for j,ax in enumerate(axes):
 ax.set_facecolor('none')
 ax.spines[['top','right','left']].set_visible(False)
 ax.set(ylim=(-.6,3.6),yticks=[3,2,1,0],yticklabels=['Europe PMC','Kubernetes','Reuters','BillSum'] if not j else [])
 ax.tick_params(axis='y',length=0)
 if j:ax.axvline(0,lw=1,color='#8497a5')
for i,p in enumerate(['abstract','kube','wire','bill']):
 rows=[t for t in c if t['panel']==p]
 v=100*sum(float(t['residual_micro']) for t in rows)/sum(float(t['total_micro']) for t in rows)
 axes[0].barh(3-i,v,height=.47,color='#236777')
 axes[0].text(v-3,3-i,f'{v:.1f}%',ha='right',va='center',color='white',weight='bold')
 for ax,k in zip(axes[1:],['X-B','B-Y']):
  for j,r in enumerate(t for t in g if t['panel']==p and t['test']==k):
   y=3-i+.27-.18*j
   color={'0':'#77899c','1':'#127769','-1':'#bf522d'}[r['sign']]
   ax.plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=2)
   ax.scatter(float(r['delta_mnat']),y,color=color,zorder=4,s=24)
axes[0].set(xlim=(0,100),xlabel='Unexplained share of KL (%)')
lim=max(abs(t) for ax in axes[1:] for t in ax.get_xlim())
for ax in axes[1:]:ax.set(xlabel='Saving (millinats per token)',xlim=(-lim,lim))
for ax,t in zip(axes,['Change left over','Confidence alone','Extra from full reset']):ax.set_title(t,pad=14,weight='bold')
f.text(.04,.106,'Within each sample the four rows show random, centered random, diagonal and centered diagonal models. Intervals adjust for 128 contrasts.',size=10)
f.text(.04,.055,'Green indicates a reliable benefit, orange a reliable cost and gray an inconclusive difference. The imitation uses both models at inference.',size=10)
f.savefig('prefix.png',dpi=150)
