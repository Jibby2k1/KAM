import numpy as np
import matplotlib.pyplot as plt
r=np.load('summary.npz')
x=r['loss'].mean(-1)
navy='#162e46';teal='#00766c';orange='#bd5329';purple='#7153aa'
fig,axs=plt.subplots(1,2,figsize=(11,5.2),sharey=True)
fig.subplots_adjust(left=.1,right=.965,top=.735,bottom=.245,wspace=.12)
fig.text(.038,.91,'Does the radial advantage survive a wider model?',size=17,weight='bold',color=navy)
fig.text(.038,.835,'Loss saved over dot attention   /   Positive favors radial   /   Same 4,096 evaluation articles per source throughout',size=10)
steps=[128,256,512,768,1024]
for j,a in enumerate(axs):
 a.set_title(['CNN/DailyMail','PubMed'][j],loc='left',weight='bold',size=12,color=navy)
 a.axhline(0,c=navy,lw=.85);a.axvline(512,ls='--',c='#81848a',lw=.9)
 for i,color in enumerate([orange,teal]):
  y=(x[i,j,:,0]-x[i,j,:,1])*1000
  a.plot(steps,y.T,color=color,lw=.8,alpha=.18)
  a.plot(steps,y.mean(0),marker='o',color=color,lw=2.4,label=['Width 96','Width 192'][i])
 a.spines[:].set_visible(False);a.tick_params(length=0,pad=6);a.set_xticks(steps);a.grid(axis='y',alpha=.15)
 a.set_xlabel('Training updates')
axs[0].set_ylabel('Millinats per target')
axs[0].legend(ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(-.15,-.24))
fig.text(.395,.065,'Thin lines show the nine starts. The dashed line marks the previous budget.',size=9)
fig.savefig('scale.png',dpi=165)
fig,axs=plt.subplots(1,2,figsize=(11,4.9),sharex=True,sharey=True)
fig.subplots_adjust(left=.18,right=.97,top=.72,bottom=.2,wspace=.13)
fig.text(.038,.91,'What changes when the key penalty stops sending gradients?',size=16,weight='bold',color=navy)
fig.text(.038,.826,'Loss saved by full radial attention at width 192 and 1,024 updates   /   Positive favors full radial',size=10)
for j,a in enumerate(axs):
 a.set_title(['CNN/DailyMail','PubMed'][j],loc='left',weight='bold',size=12,color=navy)
 a.axvline(0,c=navy,lw=.85)
 for i,(k,color) in enumerate([(0,navy),(3,orange),(2,teal)]):
  y=(x[1,j,:,k,-1]-x[1,j,:,1,-1])*1000
  a.scatter(y,2-i+np.linspace(-.18,.18,9),color=color,alpha=.48,lw=0,s=25)
  a.scatter(y.mean(),2-i,marker='D',color=color,edgecolor='white',lw=.8,s=70,zorder=4)
 a.spines[:].set_visible(False);a.tick_params(length=0,pad=6)
 a.set_yticks([2,1,0],['Dot','Sharpened dot','Detached penalty'])
 a.set_ylim(-.48,2.48);a.grid(axis='y',alpha=.2);a.locator_params(axis='x',nbins=5)
fig.text(.038,.055,'Millinats per target   /   Dots show paired starts and diamonds show their means.',size=10)
fig.savefig('backward.png',dpi=165)
