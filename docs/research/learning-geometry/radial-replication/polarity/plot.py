import numpy as np
import matplotlib.pyplot as plt
a=np.load('replication.npz')
z=a['z'][:,:,:,:,3].mean(3)*100
pos=a['pos']
fig,axes=plt.subplots(1,2,figsize=(11.6,5.8))
fig.subplots_adjust(left=.075,right=.966,bottom=.25,top=.71,wspace=.18)
ink='#142e42'
fig.text(.037,.895,'When the other three bits give away the answer',weight='bold',fontsize=21,color=ink)
fig.text(.037,.812,'Each line follows one start. A query passes only if every one of the 16 possible assignments is answered correctly.',color=ink,fontsize=11)
for i,ax in enumerate(axes):
 for y,q in zip(z[:,:,i],pos):
  ax.plot([0,1],y,color='#117c78' if q else '#c65829',lw=1.25,alpha=.46)
 for j,y in enumerate(z[:,:,i].mean(0)):
  ax.scatter(j,y,s=94,color=ink,edgecolor='white',zorder=3)
  ax.text(j+(.06 if j else -.06),y,f'{y:.1f}%',va='center',ha='left' if j else 'right',weight='bold',fontsize=13,color=ink)
 ax.set_title(['Shared dot reader','Separate name and value paths'][i],color=ink,weight='bold',fontsize=13)
 ax.set_xlim(-.43,1.43)
 ax.set_ylim(-3,104)
 ax.set_xticks([0,1],['Opposite pairs','Independent bits'])
 ax.set_yticks(range(0,101,25),[f'{i}%' for i in range(0,101,25)])
 ax.grid(axis='y',alpha=.22)
 ax.spines[['top','left','right']].set_visible(False)
 ax.tick_params(length=0,pad=8)
fig.text(.065,.102,'● Positive initial readout',color='#117c78',weight='bold')
fig.text(.30,.102,'● Negative initial readout',color='#c65829',weight='bold')
fig.text(.562,.102,'● Average across 32 starts',color=ink,weight='bold')
fig.text(.065,.045,'Synthetic names  /  32 held families  /  512 queries per start  /  Same names and updates in both training conditions',color=ink)
fig.savefig('polarity.png',dpi=170)
fig.savefig('thumb.png',dpi=75)
