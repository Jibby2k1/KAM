import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
r=np.load('response.npz'); y=r['labels'];pred=r['positive'].mean(1)[:,-1]
idx=np.argsort(y.sum(0),kind='stable')
col=LinearSegmentedColormap.from_list('bit',['#ad4225','#f9f5ee','#126886'])
fig,axs=plt.subplots(1,4,figsize=(11,7.6))
fig.subplots_adjust(left=.14,right=.98,top=.77,bottom=.155,wspace=.28)
ink='#192f45'
fig.text(.04,.91,'Which question changes the answer?',fontsize=22,weight='bold',color=ink)
fig.text(.04,.85,'Read each row across four questions. A model that follows the name should reproduce the first panel.',fontsize=11,color=ink)
for i,(ax,t,a) in enumerate(zip(axs,['Correct bit','Majority rule','Dot','Radial'],[(y+1)/2,np.tile((np.sign(y.sum(0))+1)/2,(4,1)),*pred])):
 ax.imshow(a[:,idx].T,aspect='auto',cmap=col,vmin=0,vmax=1)
 ax.set_xticks(range(4),['A','B','C','D']);ax.set_yticks(range(16),[''.join(str(int(k>0)) for k in y[:,j]) for j in idx] if i==0 else [])
 ax.set_title(t,weight='bold',color=ink)
 ax.tick_params(length=0)
 for p in (4.5,10.5):ax.axhline(p,color=ink,lw=1.5)
 ax.set_xticks(np.arange(.5,4),minor=True);ax.set_yticks(np.arange(.5,16),minor=True)
 ax.grid(which='minor',color='white',lw=.5);ax.tick_params(which='minor',length=0)
 ax.spines[:].set_visible(False)
axs[0].set_ylabel('Assigned bits in record order',labelpad=10)
fig.text(.09,.069,'■ Answer 0',color='#ad4225',weight='bold')
fig.text(.26,.069,'■ Answer 1',color='#126886',weight='bold')
fig.text(.415,.069,'Pale cells indicate a near-even split. Majority ties get half credit.',fontsize=10,color=ink)
fig.text(.09,.022,'Each model cell averages 128 name sets and nine starts after 1,024 updates. Independent-target training.',color=ink,fontsize=10)
fig.savefig('responses.png',dpi=165);fig.savefig('preview.png',dpi=75)
