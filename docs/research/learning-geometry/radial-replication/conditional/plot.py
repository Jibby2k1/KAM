import numpy as np
from matplotlib import pyplot as plt
z=np.load('transfer/aggregate.npz')['z'].mean(3)
fig,axs=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1,1.32]})
fig.subplots_adjust(left=.045,right=.97,top=.7,bottom=.205,wspace=.46)
ink='#162f43';cols=['#196482','#c25a24']
fig.text(.04,.881,'Four patterns. Two ways to teach lookup.',fontsize=22,color=ink,weight='bold')
fig.text(.04,.8,'Only the partner changes. In the second set the other three values stay fixed as the target switches.',fontsize=12,color=ink)
a=axs[0]
for j,label in enumerate(['Opposite partner','Independent target']):
 a.text(5*j+1.5,4.55,label,ha='center',weight='bold',color=ink,fontsize=10)
 for k,t in enumerate(['T','P','A','B']):a.text(5*j+k,3.8,t,ha='center',color=ink)
 for r,(y,u) in enumerate([(1,1),(-1,1),(1,-1),(-1,-1)]):
  for k,b in enumerate([y,-y if not j else u,u,-u]):
   a.text(j*5+k,3-r,'+' if b>0 else '−',ha='center',va='center',fontsize=14,weight='bold',color='white',bbox=dict(boxstyle='round,pad=.25',edgecolor='none',facecolor=cols[int(b<0)]))
a.set(xlim=(-.7,8.7),ylim=(-.6,5));a.axis('off')
a=axs[1]
for i,c in enumerate(cols):
 y=np.arange(4)+i*.32
 vals=z[:,:,i,3].mean(0)*100
 a.barh(y,vals,height=.28,color=c,label=['Shared dot','Split'][i])
 for yy,v in zip(y,vals):a.text(v+1,yy,f'{v:.1f}%',va='center',fontsize=9,color=ink)
a.set_yticks(np.arange(4)+.16,['Opposite\npartner','Independent\ntarget','Identical\npartner','Random\nbits'])
a.set_xlim(0,109);a.invert_yaxis();a.set_xticks([])
a.spines[:].set_visible(False);a.tick_params(length=0)
a.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.16))
fig.text(.045,.102,'T = target    P = partner    A, B = auxiliary records',fontsize=10,color=ink)
fig.text(.495,.102,'Queries correct across all 16 assignments, averaged over 32 starts',fontsize=10,color=ink)
fig.text(.045,.034,'Fresh synthetic names  /  32 held families  /  512 queries per start  /  All four patterns are equally frequent in each illustrated condition.',fontsize=10,color=ink)
fig.savefig('conditional.png',dpi=170);fig.savefig('thumb.png',dpi=75)
