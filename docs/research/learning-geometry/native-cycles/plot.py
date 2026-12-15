import csv,numpy as np
from matplotlib import pyplot as plt
rows=lambda k:list(csv.DictReader(open(k+'.csv')))
geo=rows('geometry')
tests=rows('gates')
fig,axes=plt.subplots(1,2,figsize=(12,6.8),gridspec_kw={'width_ratios':[1,1.35]})
fig.subplots_adjust(top=.72,left=.10,right=.94,wspace=.57,bottom=.24)
fig.set_facecolor('#faf9f5')
fig.text(.052,.90,'Does a shared preference explain the offset?',size=22,weight='bold',color='#102841')
fig.text(.052,.828,'Left, a hindsight fit to attention on real text. Right, the cost of removing the offset during prediction.',size=12)
for ax in axes:
 ax.set_facecolor('none')
 ax.spines[['top','right','left']].set_visible(False)
 ax.tick_params(axis='y',length=0)
ax=axes[0]
for i,c in enumerate(['native','signed','permuted']):
 for j,age in enumerate(['128','512']):
  z=[r for r in geo if r['age']==age and r['control']==c]
  v=100*sum(float(r['residual_micro']) for r in z)/sum(float(r['whole_micro']) for r in z)
  y=2-i+.15-.3*j
  ax.barh(y,v,height=.26,color=['#91c4bf','#146e70'][j])
  ax.text(v+2,y,f'{v:.1f}%',va='center',fontsize=10)
ax.set(yticks=[2,1,0],yticklabels=['Original','Sign flip','Shuffle'],xlim=(0,119),xticks=[0,25,50,75,100],xlabel='Attention KL left unexplained (%)')
ax.set_title('Best shared fit per passage',loc='left',weight='bold',pad=14)
ax=axes[1]
ax.axvline(0,color='#888',lw=1)
for j,p in enumerate(['abstract','kube','wire','bill']):
 for i,r in enumerate(t for t in tests if t['panel']==p and t['test']=='delete' and t['age']=='512'):
  y=3-j+.27-.18*i
  color='#bb4d2c' if int(r['sign']) else '#6c8196'
  ax.plot([float(r[k]) for k in ('low','high')],[y,y],lw=2,color=color)
  ax.scatter(float(r['delta_mnat']),y,color=color,s=25,zorder=4)
ax.set(yticks=[3,2,1,0],yticklabels=['Europe PMC','Kubernetes','Reuters','BillSum'],xlabel='Change in loss (millinats per token)')
ax.set_title('Effect of deletion at update 512',loc='left',weight='bold',pad=14)
fig.text(.10,.106,'Light bars show step 128. Dark bars show 512.',fontsize=10)
fig.text(.565,.106,'Orange marks effects that passed the decision rule.',fontsize=10)
fig.text(.052,.04,'Each group shows random, centered random, diagonal and centered diagonal fits. Intervals adjust for 240 comparisons.',fontsize=10)
fig.savefig('native-cycles.png',dpi=150)
