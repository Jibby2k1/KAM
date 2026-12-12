import matplotlib.pyplot as plt
import numpy as np
r=np.load('clock.npz')
ink='#172f45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,3,figsize=(12,5.5))
fig.subplots_adjust(left=.07,right=.97,top=.71,bottom=.19,wspace=.25)
fig.text(.05,.91,'Early and late disruptions under a fixed learning rate',fontsize=19,weight='bold')
fig.text(.05,.84,'Paired starts averaged over two article orders   /   128 disrupted updates followed by 128 normal updates',fontsize=11)
for i,x in enumerate(r['x']):
 for a,k,j,color in [(1,128,1,'#007871'),(2,640,4,'#bf5028')]:
  y=1000*(x[:,:,a,j:j+2]-x[:,:,0,j:j+2]).mean((1,3))
  z=r['motion'][i][:,:,a,k:k+128,0].sum(-1).mean(1)
  for ax,d in zip(axs,[y[:,0],y[:,1],z]):
   pos=i+(.13 if a==2 else -.13)
   ax.scatter(pos+np.linspace(-.05,.05,9),d,c=color,alpha=.52,s=20)
   ax.scatter(pos,d.mean(),s=80,c=color,marker='D',edgecolors='white',label=['Earlier','Later'][a-1])
for ax,title in zip(axs,['Excess loss at switch-off','Excess loss after recovery','Key weight path length']):
 ax.set_title(title,weight='bold',fontsize=11)
 ax.set_xticks([0,1],['News','PubMed'])
 ax.set_xlim(-.45,1.45)
 ax.grid(axis='y',alpha=.2)
 ax.spines[:].set_visible(False)
 if ax!=axs[2]:ax.axhline(0,color=ink,lw=.9)
axs[0].set_ylabel('Millinats per target')
h,l=axs[0].get_legend_handles_labels()
fig.legend(h[:2],l[:2],loc='center',bbox_to_anchor=(.5,.78),frameon=False,ncol=2)
fig.text(.05,.055,'Diamonds mark means. Each dot is one start. Path length sums the norms of the first-layer key weight steps during disruption.',fontsize=10)
fig.savefig('clock.png',dpi=175)
