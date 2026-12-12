import matplotlib.pyplot as plt
import numpy as np
fig,ax=plt.subplots(2,2,figsize=(12,7.5),sharex=True)
fig.subplots_adjust(left=.1,right=.96,bottom=.16,top=.78,wspace=.17,hspace=.32)
ink='#152e46'
fig.text(.04,.915,'When does the first-layer penalty start to matter?',fontsize=21,color=ink,weight='bold')
fig.text(.04,.845,'Gain from removing the penalty, in millinats per overall target. Positive values favor removal.',fontsize=12,color=ink)
for i,p in enumerate(['stdlib','numpy']):
 a=np.load(p+'.npz')['means'][...,0]
 for j,values in enumerate([a.sum(-1),a[...,3]]):
  ax1=ax[i,j]
  for ix,(v,c) in enumerate(zip(values,['#007490','#db662a','#654bb3','#14805c'])):
   y=v.mean(1)
   x=[0,128,256,512,768,1024]
   m=y.mean(0)
   ax1.plot(x,m,'o-',color=c,label=['News A + Med A','News A + Med B','News B + Med A','News B + Med B'][ix],ms=4,lw=2)
  ax1.set_title(['Standard library','NumPy'][i]+'   /   '+['All targets','Continuation contribution'][j],loc='left',weight='bold',color=ink)
  ax1.axhline(0,color=ink,alpha=.4,lw=.8)
  ax1.grid(alpha=.13)
  ax1.spines[:].set_visible(False)
  ax1.set_xticks(x)
  ax1.tick_params(length=0,pad=5)
  if i:ax1.set_xlabel('Training updates')
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,.02),frameon=False)
fig.savefig('trajectory.png',dpi=180)
