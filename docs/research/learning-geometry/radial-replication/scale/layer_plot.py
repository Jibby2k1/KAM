import numpy as np
import matplotlib.pyplot as plt
r=np.load('layers.npz')
ink='#142e45'
colors=['#00796c','#bc521c','#484391']
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':11})
fig,axs=plt.subplots(2,2,figsize=(11,7.7),sharex=True,sharey='row')
fig.subplots_adjust(left=.11,right=.96,top=.76,bottom=.14,hspace=.24,wspace=.13)
fig.text(.06,.925,'Prediction and attention spread tell different stories',fontsize=20,weight='bold')
fig.text(.06,.875,'Change from blocking both key penalties during backpropagation  ·  Mean of nine starts',fontsize=12)
for i,src in enumerate(['News','PubMed']):
 x=r['x'][i].mean((0,-1))
 e=r['stats'][i,:,:,1:,1,:,2].mean((0,-1))
 axs[0,i].set_title(src,weight='bold')
 for j,y in enumerate([(x[0]-x)*1000,e-e[0]]):
  ax=axs[j,i]
  ax.spines[:].set_visible(False)
  ax.grid(axis='y',alpha=.22)
  ax.axhline(0,lw=1,color=ink)
  for v,c,name,m in zip([1,2,3],colors,['Layer 1 only','Layer 2 only','Both layers'],'os^'):
   ax.plot([128,256,512,768,1024],y[v],marker=m,color=c,lw=2.3,label=name,ls='--' if v==3 else '-')
  ax.set_xticks([128,256,512,768,1024])
 axs[1,i].set_xlabel('Training updates')
axs[0,0].set_ylabel('Held loss saved\n(millinats per token)')
axs[1,0].set_ylabel('Layer 2 attention entropy\nchange (nats)')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.825),frameon=False,ncol=3)
fig.text(.06,.03,'Higher means better prediction above and more diffuse attention below. Entropy uses 32 fixed training prefixes.',fontsize=10)
fig.savefig('layers.png',dpi=175)
