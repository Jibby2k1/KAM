import matplotlib.pyplot as plt
import numpy as np
r=np.load('route.npz')
ink='#182e44'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(2,2,figsize=(11,7.5),sharex='row',sharey='row')
fig.subplots_adjust(left=.19,right=.96,top=.82,bottom=.13,hspace=.28,wspace=.12)
fig.text(.045,.93,'What happens when the gradient goes to a different key?',fontsize=18,weight='bold')
fig.text(.045,.88,'Change in held loss relative to full radial attention   /   Positive values mean worse predictions',fontsize=12)
names=['Dot','First only','Second only','Rotate within','Match within','Match across']
colors=['#546477','#9565a5','#2665ab','#cd6824','#a33038','#008174']
for i,src in enumerate(['News','PubMed']):
 x=r['x'][i].mean(-1)
 y=1000*(x[:,[0,2,3,5,6,7]]-x[:,1:2])
 ax,bx=axs[:,i]
 ax.set_title(src,weight='bold')
 for j,(name,c) in enumerate(zip(names,colors)):
  v=y[:,j,-1]
  ax.scatter(v,5-j+np.linspace(-.12,.12,9),s=15,c=c,alpha=.52)
  ax.scatter(v.mean(),5-j,c=c,marker='D',edgecolors='white',s=61)
  bx.plot([128,256,512,768,1024],y[:,j].mean(0),color=c,lw=2,marker='o',ms=4,ls='--' if j<3 else '-')
 ax.set_yticks(range(6),names[::-1])
 ax.axvline(0,color=ink,lw=.9)
 ax.set_xlabel('Final excess loss (millinats/token)')
 bx.axhline(0,color=ink,lw=.9)
 bx.set_xticks([128,256,512,768,1024])
 bx.set_xlabel('Training updates')
 for a in (ax,bx):
  a.spines[:].set_visible(False)
  a.grid(alpha=.15)
axs[1,0].set_ylabel('Mean excess loss\n(millinats/token)')
fig.text(.045,.035,'Dots show nine paired starts. Diamonds show means. Matched rotations preserve local gradient magnitudes as a set.',fontsize=10)
fig.savefig('route.png',dpi=180)
