import csv,numpy as np
from matplotlib import pyplot as plt
def read(f):return list(csv.DictReader(open(f+'.csv')))
g=read('gates')
b=read('book-gates')
geo=read('geometry')
f,axes=plt.subplots(1,3,figsize=(13.5,6.7),facecolor='#faf9f5',gridspec_kw=dict(width_ratios=[.85,1.1,1.1]))
f.subplots_adjust(top=.72,bottom=.23,left=.114,right=.96,wspace=.24)
f.text(.04,.9,'How much does a confidence adjustment explain?',fontsize=22,color='#102841',weight='bold')
f.text(.04,.824,'The first panel asks whether a single multiplier can reproduce the edit. The other two ask whether the edit still improves prediction.',fontsize=11)
for j,ax in enumerate(axes):
 ax.set_facecolor('none')
 ax.spines[['top','right','left']].set_visible(False)
 ax.tick_params(axis='y',length=0)
 ax.set(yticks=[3,2,1,0],yticklabels=['Europe PMC','Kubernetes','Reuters','BillSum'] if not j else [],ylim=(-.6,3.6))
 if j:ax.axvline(0,color='#8497a5',lw=1)
for i,p in enumerate(['abstract','kube','wire','bill']):
 rows=[t for t in geo if t['panel']==p]
 v=100*sum(float(t['residual_micro']) for t in rows)/sum(float(t['total_micro']) for t in rows)
 axes[0].barh(3-i,v,height=.47,color='#236777')
 axes[0].text(v-3,3-i,f'{v:.1f}%',ha='right',va='center',color='white',weight='bold')
 for ax,data,k in [(axes[1],g,'labelNative-labelReset'),(axes[2],b,'rawScaled-resetScaled')]:
  for j,r in enumerate(t for t in data if t['panel']==p and t['test']==k):
   y=3-i+.27-.18*j
   color={'0':'#77899c','1':'#127769','-1':'#bf522d'}[r['sign']]
   ax.plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=2)
   ax.scatter(float(r['delta_mnat']),y,color=color,zorder=4,s=24)
axes[0].set(xlim=(0,100),xlabel='Unexplained share of KL (%)')
for ax in axes[1:]:ax.set_xlabel('Reset saving (millinats per token)')
for ax,t in zip(axes,['Best fit in hindsight','Fit on training labels','Fit on book labels']):
 ax.set_title(t,pad=14,weight='bold')
f.text(.05,.105,'Each comparison fits separate temperatures for the original and edited models. Green favors reset, orange favors original, gray is inconclusive.',size=10)
f.text(.05,.052,'Rows within each sample show random, centered random, diagonal and centered diagonal variants. Intervals adjust for 128 contrasts per study.',size=10)
f.savefig('temperature.png',dpi=158)
