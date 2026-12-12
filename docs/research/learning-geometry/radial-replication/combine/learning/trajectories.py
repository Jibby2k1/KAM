import numpy as np
import matplotlib.pyplot as plt
z=np.load('aggregate.npz')['z'][:,:,:,1,:,:,2].mean(-1)
x=np.array([0,64,128,256,512,1024,1280,1536,1792,2048])
fig,axs=plt.subplots(1,2,figsize=(12.6,5.9))
fig.subplots_adjust(left=.07,right=.97,top=.71,bottom=.245,wspace=.19)
ink='#152b41'
fig.text(.042,.875,'Does more training change the verdict?',fontsize=21,color=ink,weight='bold')
fig.text(.042,.79,'Thin lines show individual runs. Thick lines show the mean. The vertical rule marks the original stopping point.',color=ink,fontsize=11)
for i,a in enumerate(axs):
 for j,c in enumerate(['#216889','#c15423']):
  a.plot(x,z[i,:,j].T*100,lw=.78,color=c,alpha=.18)
  a.plot(x,z[i,:,j].mean(0)*100,lw=2.7,color=c,label=['Raw letters','Pooled name'][j],marker='o',ms=4)
 a.axvline(1024,ls=':',color=ink,alpha=.7)
 a.set_xticks([0,512,1024,1536,2048])
 a.set_ylim(-3,104)
 a.set_title(['Dot attention','Radial attention'][i],color=ink,weight='bold')
 a.set_xlabel('Training updates')
 a.grid(axis='y',alpha=.25);a.spines[['top','right','left']].set_visible(False)
axs[0].set_ylabel('All 16 assignments correct (%)')
fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.06),frameon=False)
fig.text(.04,.04,'Same 32 starts and 64 held families  /  No checkpoint selection  /  All four models continued through eight epochs',color=ink,fontsize=10)
fig.savefig('runs.png',dpi=160);fig.savefig('tiny.png',dpi=75)
