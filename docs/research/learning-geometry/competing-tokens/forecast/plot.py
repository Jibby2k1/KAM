from reproduce import load,compute
import matplotlib.pyplot as plt
import numpy as np
rs=[compute(load(i)) for i in range(2)]
fig,(a,b)=plt.subplots(1,2,figsize=(11.5,5.0),gridspec_kw={'width_ratios':[1.28,1]})
fig.subplots_adjust(top=.71,bottom=.23,left=.16,right=.97,wspace=.2)
navy='#183147';grey='#737e93';teal='#08736c';rust='#be5422'
fig.text(.04,.91,'Past text predicts the cost of opposite moves averaged together',weight='bold',size=15,color=navy)
fig.text(.04,.83,'News training   /   Forecasts calibrated on the first 16 probes and evaluated on the following 32',size=11)
for ax,field,title in [(a,'mae','Reflected cost error'),(b,'accuracy','Correct order at equal distance')]:
 for k,colour,label in [(0,grey,'Distance squared'),(1,rust,'Current KL'),(2,teal,'Previous KL')]:
  v=np.stack([r[field][:,:,:,0,k].mean(2) for r in rs]).reshape(4,9)
  if field=='accuracy':v*=100
  for i,row in enumerate(v):
   y=3-i+(1-k)*.2
   ax.scatter(row,np.full(9,y),s=16,alpha=.38,color=colour,lw=0)
   ax.scatter(row.mean(),y,s=55,marker='D',color=colour,edgecolor='white',lw=.6,label=label if i==0 else None)
 ax.set_title(title,loc='left',weight='bold',size=12,color=navy)
 ax.set_ylim(-.45,3.45);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5);ax.grid(axis='y',alpha=.16)
 ax.set_yticks([3,2,1,0],['Replay   ·   dot','Replay   ·   radial','Fresh   ·   dot','Fresh   ·   radial'] if ax is a else ['']*4)
a.set_xlabel('Millinats per token   ·   lower is better',labelpad=8)
a.set_xlim(left=0)
b.set_xlabel('Percent   ·   higher is better',labelpad=8)
b.axvline(50,ls='--',color=grey,lw=.8)
a.legend(loc='upper left',bbox_to_anchor=(-.35,-.25),frameon=False,ncol=3)
fig.text(.60,.042,'Purple crosses show forward accuracy with previous KL.',size=9)
fig.savefig('forecast.png',dpi=170)
for i in range(2):
 g=load(i)[:,:,16:,:,0]
 pred=g[...,6].mean(-1)
 y=g[...,0,0]
 right=.5+.5*np.sign(pred[...,1,:]-pred[...,0,:])*np.sign(y[...,1,:]-y[...,0,:])
 for j,x in enumerate(right.mean((1,2,3,4))):
  b.scatter(x*100,3-2*i-j-.2,s=65,color='#7935ab',marker='x',lw=2,zorder=4)
fig.savefig('forecast.png',dpi=170)
