import csv,numpy as np
from matplotlib import pyplot as p
read=lambda k:list(csv.DictReader(open(k+'.csv')))
g=read('gates');c=read('credit')
panels=['abstract','kube','wire','bill']
labels=['Europe PMC','Kubernetes','Reuters','BillSum']
f,axes=p.subplots(1,2,figsize=(12,7),facecolor='#faf9f5')
f.subplots_adjust(left=.145,right=.95,top=.72,bottom=.22,wspace=.42)
f.text(.05,.9,'What did the learned directions contribute?',size=22,weight='bold',color='#102841')
f.text(.05,.823,'Separate changes in length, common rotation and the angle between two directions. Positive values mean lower loss with the feature.',size=11)
for ax in axes:
 ax.set_facecolor('none')
 ax.spines[['top','right','left']].set_visible(False)
 ax.set(yticks=[3,2,1,0],yticklabels=labels,xlabel='Millinats per predicted token')
 ax.axvline(0,color='#8497a5',lw=1)
 ax.tick_params(axis='y',length=0)
for i,panel in enumerate(panels):
 for j,(k,label,color) in enumerate([('length','Length','#32668c'),('rotation','Rotation','#168370'),('shear','Separation','#b7562e')]):
  y=3-i+.21-.21*j
  v=[float(r[k]) for r in c if r['panel']==panel]
  axes[0].scatter(v,[y]*len(v),c=color,alpha=.7,s=26,label=label if i==0 else None)
 for j,r in enumerate(t for t in g if t['panel']==panel and t['test']=='train110-111'):
  y=3-i+.27-.18*j
  color='#b7562e' if int(r['sign']) else '#688096'
  axes[1].plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=2)
  axes[1].scatter(float(r['delta_mnat']),y,color=color,zorder=3,s=26)
axes[0].set_title('Credit averaged over release orders',loc='left',weight='bold',pad=16)
axes[1].set_title('Cost of keeping a right angle',loc='left',weight='bold',pad=16)
axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False,columnspacing=.8,handletextpad=.2)
f.text(.567,.10,'All intervals fit inside the ±0.1 tolerance.',fontsize=10)
f.text(.05,.038,'Four variants per sample. The right panel compares trained models with and without freedom to change separation. Intervals adjust for 256 contrasts.',fontsize=10)
f.savefig('rotation.png',dpi=150)
