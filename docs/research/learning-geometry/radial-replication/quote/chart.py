import numpy as np
import matplotlib.pyplot as plt
names=['stdlib','numpy','xsum','bills','arxiv','c4','news','med']
labels=['Python','NumPy','XSum','BillSum','arXiv','C4','News','PubMed']
fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True,sharex=True)
fig.subplots_adjust(left=.11,right=.97,top=.735,bottom=.2,wspace=.11)
ink='#162e42'
fig.text(.03,.925,'Can changing 5,835 punctuation tokens repair a prediction gap?',fontsize=18,color=ink,weight='bold')
fig.text(.03,.846,'Loss saved versus original training, in millinats per target. Positive values favor the change.',fontsize=11,color=ink)
for k,ax in enumerate(axes):
 for j,p in enumerate(names):
  f=np.load(p+'.npz')['fits'].mean((1,2))[:,k,0]*1000
  for i,c,l,delta in zip([1,2,3],['#047594','#bd4c2a','#7e52ab'],['Train with double quotes','Train with backticks','Adjust output only'],[.23,0,-.23]):
   y=7-j+delta
   ax.plot([0,f[0]-f[i]],[y,y],lw=2,c=c)
   ax.scatter(f[0]-f[i],y,c=c,s=28,label=l if not j else None,zorder=5)
 ax.set_title(['Dot attention','Radial attention'][k],loc='left',weight='bold',color=ink,pad=10)
 ax.set_yticks(np.arange(8)[::-1],labels);ax.axvline(0,lw=1,c=ink)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
 ax.grid(axis='x',alpha=.16)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.06),ncol=3,frameon=False)
fig.text(.03,.03,'All eight panels were previously opened. The treatment and control change the same token positions. Every evaluation target stays fixed.',fontsize=10,color=ink)
fig.savefig('quote.png',dpi=180)
