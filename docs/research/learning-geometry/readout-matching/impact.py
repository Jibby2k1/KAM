import csv,numpy as np
from matplotlib import pyplot as plt
rows=list(csv.DictReader(open('gates.csv')))
f,axes=plt.subplots(1,3,figsize=(13,6.4),facecolor='#faf9f5')
f.subplots_adjust(left=.123,right=.965,top=.72,bottom=.23,wspace=.2)
f.text(.04,.898,'Do matched weights actually predict better?',fontsize=21,color='#102841',weight='bold')
f.text(.04,.83,'Compare the same imported weights with different pairings, then ask how close they get to the recipient’s own weights.',size=11)
for col,(ax,k,title) in enumerate(zip(axes,['order-match','shuffle-match','match-own'],['Gain over index order','Gain over shuffled matches','Cost versus own weights'])):
 ax.set_facecolor('none')
 ax.spines[['top','right','left']].set_visible(False)
 ax.set(ylim=(-.6,3.6),yticks=[3,2,1,0],yticklabels=['Europe PMC','Kubernetes','Reuters','BillSum'] if not col else [],xlabel='Millinats per token')
 ax.tick_params(axis='y',length=0)
 ax.axvline(0,lw=1,color='#8497a5')
 ax.set_title(title,weight='bold',pad=14)
 for i,p in enumerate(['abstract','kube','wire','bill']):
  for j,r in enumerate(t for t in rows if t['panel']==p and t['test']==k):
   y=3-i+.27-.18*j
   color={'0':'#77899c','1':'#127769','-1':'#bf522d'}[str(int(r['sign'])*(-1 if col==2 else 1))]
   ax.plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=2)
   ax.scatter(float(r['delta_mnat']),y,color=color,zorder=4,s=24)
lim=max(abs(t) for ax in axes[:2] for t in ax.get_xlim())
for ax in axes[:2]:ax.set_xlim(-lim,lim)
f.text(.04,.10,'Green favors matching, orange favors the comparator and gray is inconclusive. The right panel shows cost and uses a separate axis.',size=10)
f.text(.04,.048,'Rows show random, centered random, diagonal and centered diagonal recipients. Intervals adjust for 128 contrasts.',size=10)
f.savefig('impact.png',dpi=150)
