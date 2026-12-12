import numpy as np,matplotlib.pyplot as plt
z=np.load('aggregate.npz')['z'].mean(3)
fig,axs=plt.subplots(1,2,figsize=(12,6.1))
fig.subplots_adjust(left=.20,right=.98,top=.72,bottom=.21,wspace=.19)
ink='#152d44'
fig.text(.045,.887,'Do trained models need their original scoring rule?',color=ink,fontsize=20,weight='bold')
fig.text(.045,.807,'Only the scoring rule changes. Dots show 32 starts on the same held paired lists. Bars show their average.',color=ink,fontsize=11)
for k,(a,title) in enumerate(zip(axs,['All 16 assignments correct (%)','Binary loss per answer (nats)'])):
 for i,col in enumerate(['#17668b','#ba5022']):
  x=z[i,:,:5,k]*(1 if k else 100)
  y=np.arange(5)+i*.36
  a.barh(y,x.mean(0),height=.33,color=col,alpha=.32)
  a.scatter(x.ravel(),(y[None,:]+np.linspace(-.115,.115,32)[:,None]).ravel(),s=8,color=col,alpha=.76,label=['Trained with dot','Trained with radial'][i])
 a.set_title(title,color=ink,weight='bold')
 a.invert_yaxis()
 a.set_yticks(np.arange(5)+.18,['Unchanged','Switch block 1','Switch block 2','Switch both','Rotate penalties\nacross heads'] if not k else [])
 a.grid(axis='x',alpha=.2);a.spines[['top','left','right']].set_visible(False)
 if not k:a.set_xlim(0,104)
 else:a.set_xlim(left=0)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.062),ncol=2,frameon=False,markerscale=2)
fig.text(.045,.028,'Switching adds a key penalty for dot and removes it for radial. Rotation uses penalties from another head at the same position.',color=ink,fontsize=10)
fig.savefig('effects.png',dpi=160);fig.savefig('preview.png',dpi=74)
