import matplotlib.pyplot as plt
import numpy as np
x=np.load('timing.npz')['x']
ink='#172f45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(11,5.3),sharey=True)
fig.subplots_adjust(left=.1,right=.96,top=.73,bottom=.22,wspace=.1)
fig.text(.055,.90,'How long does a gradient disruption last?',fontsize=19,weight='bold')
for i,src in enumerate(['News','PubMed']):
 ax=axs[i];ax.set_title(src,weight='bold')
 y=1000*(x[i]-x[i,:,0:1]).mean((0,-1))
 for j,name,c in [(1,'All updates','#49536a'),(5,'After 128','#7254a3'),(2,'1–128','#b23c27'),(3,'385–512','#006b72'),(4,'897–1,024','#d19417')]:
  ax.plot([128,256,512,768,896,1024],y[j],color=c,lw=2,marker='o',ms=4,ls='--' if j in [1,5] else '-',label=name)
 ax.axhline(0,color=ink,lw=.9)
 ax.set_xticks([128,256,512,768,896,1024])
 ax.set_xlabel('Training updates')
 ax.spines[:].set_visible(False)
 ax.grid(alpha=.15)
axs[0].set_ylabel('Excess loss over full radial\n(millinats per token)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.818),frameon=False,ncol=5)
fig.text(.055,.055,'Legend gives the updates with sign swaps. Points average nine starts. Lines connect measurements at checkpoints.',fontsize=10)
fig.savefig('timing.png',dpi=175)
