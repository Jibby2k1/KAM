import numpy as np
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(12.5,5.7),sharey=True)
ink='#172e42'
fig.subplots_adjust(left=.153,right=.98,top=.715,bottom=.22,wspace=.18)
fig.text(.032,.91,'How much does the model add to counts?',fontsize=21,color=ink,weight='bold')
fig.text(.032,.83,'Bits per decoded byte. Lower is better. Each horizontal axis starts at zero.',fontsize=11,color=ink)
for ax,key,title in zip(axes,['sklearn','matplotlib','torch'],['scikit-learn','Matplotlib','PyTorch docstrings']):
 r=np.load(key+'-agg.npz')
 v=r['fits'].mean((0,1,2))*150*r['n'].sum()/r['bytes']/np.log(2)
 for j,col in enumerate([1,3,4,5,6]):
  for arm,color in enumerate(['#127594','#bd5224']):
   if col in [1,5] and arm:continue
   pos=4-j+(0 if col in [1,5] else (.18 if not arm else -.18))
   c=ink if col in [1,5] else color
   ax.barh(pos,v[arm,col],color=c,height=.28)
   ax.text(v[arm,col]+.08,pos,'%.2f'%v[arm,col],va='center',fontsize=9,color=ink)
 ax.set_title(title,loc='left',color=ink,weight='bold',pad=10)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6);ax.grid(axis='x',alpha=.15)
 ax.set_yticks([4,3,2,1,0],['Counts','+ Model','+ Wrong prefix','Pair counts','+ Model'])
limit=max(a.get_xlim()[1] for a in axes)*1.11
for a in axes:a.set_xlim(0,limit)
fig.text(.035,.104,'Navy = counts alone       Blue = dot       Orange = radial',color=ink,weight='bold',fontsize=11)
fig.text(.035,.047,'Wrong prefixes come from different documents at the same position. Pair counts condition on the previous token.',color=ink,fontsize=10)
fig.savefig('context.png',dpi=175)
