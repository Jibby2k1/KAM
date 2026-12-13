import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
raw=list(csv.DictReader(open('events.csv')))
fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
fig.subplots_adjust(top=.73,bottom=.28,left=.16,right=.96,wspace=.12)
fig.text(.04,.89,'Why did better ranks come with worse predictions?',fontsize=21,weight='bold',color='#152e42')
fig.text(.04,.815,'Contribution to extra loss per 1,000 targets, in nats. Right of zero hurts prediction. Each dot shows the total.',fontsize=11)
for ax,ref,title in zip(axes,['scalar','sham'],['Against a fixed blend','Against a gate trained on shifted features']):
 rows=[r for r in raw if r['contrast']==ref]
 y=np.arange(len(rows))
 a=np.zeros(len(rows));b=a.copy()
 for key,label,color in [('improved_nll','Rank up, probability held or rose','#11726a'),('tie_nll','Same rank','#7bc4b7'),('flip_nll','Rank up, probability fell','#efab5a'),('worse_nll','Rank down','#b44b27')]:
  v=np.array([float(r[key])*1000 for r in rows])
  left=a if v.mean()<0 else b
  assert (v*v.mean()>=0).all()
  ax.barh(y,v,left=left,label=label,color=color,height=.52)
  left+=v
 np.testing.assert_allclose(a+b,[float(r['nll'])*1000 for r in rows],atol=1e-10)
 ax.scatter(a+b,y,c='#102434',edgecolors='white',s=64,zorder=3)
 ax.axvline(0,color='#112f3b',lw=.9);ax.set_xlim(-52,52);ax.set_title(title,fontsize=12,pad=11)
 ax.set_yticks(y,[r['panel'].upper()+'  /  '+r['arch'].capitalize() for r in rows]);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,.105),frameon=False)
fig.text(.04,.05,'Each row averages all targets across 24 fits on an opened panel. Contributions account for changes in loss, without isolating their cause.',fontsize=10)
fig.savefig('events.png',dpi=165)
