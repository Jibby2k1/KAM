import matplotlib.pyplot as plt
import numpy as np
r=np.load('factor.npz')
ink='#172f45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(2,2,figsize=(11,7.8),sharex='row',sharey='row')
fig.subplots_adjust(left=.12,right=.96,top=.78,bottom=.14,hspace=.29,wspace=.1)
fig.text(.06,.93,'Changing the sign or size of a learning signal',fontsize=20,weight='bold')
fig.text(.06,.88,'First layer   /   Mean of nine starts   /   Dashed curves turn the gradient through the same local angle',fontsize=11)
for i,src in enumerate(['News','PubMed']):
 x=r['x'][i].mean((0,-1))
 y=1000*(x-x[0])
 z=r['probe'][i].mean(0)[:,:,2]
 ax,bx=axs[:,i]
 ax.set_title(src,weight='bold')
 for j,name,c in [(1,'Swap sign','#b23c27'),(2,'Swap size','#006b72'),(4,'Sign angle','#b23c27'),(5,'Size angle','#006b72'),(3,'Swap both','#7254a3')]:
  style=dict(color=c,lw=2,marker='o' if j<4 else 's',ms=4,ls='--' if j>3 else '-',label=name)
  ax.plot([128,256,512,768,1024],y[j],**style)
  bx.plot([1,128,256,512,768,1024],z[j],**style)
 ax.axhline(0,color=ink,lw=.9)
 bx.axhline(1,color=ink,lw=.9)
 ax.set_xticks([128,256,512,768,1024])
 bx.set_xticks([1,128,256,512,768,1024])
 bx.set_xlabel('Training updates')
 for a in (ax,bx):
  a.spines[:].set_visible(False)
  a.grid(alpha=.15)
axs[0,0].set_ylabel('Excess loss over full radial\n(millinats per token)')
axs[1,0].set_ylabel('Key weight step cosine\nvs unmodified step')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.837),frameon=False,ncol=5)
fig.text(.06,.035,'Higher loss means worse predictions. A cosine of one means the two AdamW steps point the same way from the same state.',fontsize=10)
fig.savefig('factor.png',dpi=175)
