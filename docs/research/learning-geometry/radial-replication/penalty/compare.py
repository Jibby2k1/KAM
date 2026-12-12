import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
fig.subplots_adjust(left=.16,right=.97,top=.72,wspace=.14,bottom=.22)
ink='#162c42'
fig.text(.03,.90,'Do the two layers need the same attention rule?',fontsize=21,color=ink,weight='bold')
fig.text(.03,.82,'Change in next-token loss relative to trained radial attention. Left of zero is better.',fontsize=12,color=ink)
for ax,name,file in zip(axes,['Python standard library  ·  234 modules','NumPy  ·  48 modules'],['aggregate.npz','numpy-panel.npz']):
 f=np.load(file)['fits'][...,0].sum(-1).mean(2)*1000
 v=(f[:,:,[0,4,5,2]]-f[:,:,1:2])
 for i in range(2):
  y=np.arange(4)[::-1]+.12*(1-2*i)
  c=['#147895','#bb4f22'][i]
  ax.scatter(v[i].T.ravel(),np.repeat(y,9),s=24,color=c,alpha=.38,linewidths=0)
  ax.scatter(v[i].mean(0),y,marker='D',color=c,s=60,edgecolor='white',label='Training sample '+'AB'[i])
 ax.set_title(name,loc='left',color=ink,weight='bold',fontsize=13,pad=13)
 ax.axvline(0,color=ink,linewidth=1)
 ax.set_yticks([3,2,1,0],['Trained dot','Remove first','Remove second','Remove both'])
 ax.set_xlabel('Millinats per target',labelpad=10)
 ax.set_ylim(-.5,3.5)
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=5)
 ax.grid(axis='x',alpha=.2)
lo=min(a.get_xlim()[0] for a in axes);hi=max(a.get_xlim()[1] for a in axes)
for a in axes:a.set_xlim(lo,hi)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower left',bbox_to_anchor=(.01,.01),frameon=False)
fig.text(.46,.05,'Each dot averages two orders for one start. Diamonds show means.',color=ink,fontsize=10)
fig.savefig('compare.png',dpi=180)
