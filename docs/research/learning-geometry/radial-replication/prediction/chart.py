from matplotlib import pyplot as plt
import numpy as np
r=np.load('prediction.npz')['x']
ink='#172f45'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(11,5.5),sharex=True,sharey=True)
fig.subplots_adjust(left=.09,right=.94,top=.72,bottom=.2,wspace=.17)
fig.text(.05,.91,'How much of a prediction change reaches the loss?',fontsize=19,weight='bold')
fig.text(.05,.85,'After 128 recovery steps   /   Average over two article orders and nine paired starts',fontsize=11)
for i,ax in enumerate(axs):
 a=1000*r[i,:,:, :,1].mean((1,3))
 for j,(c,label) in enumerate([('#b95720','Distribution change (KL)'),('#008579','Observed token term'),('#7560ba','Net loss change')]):
  v=a[:,:,[1,2,0][j]]
  centers=np.array([0.,1.])+(j-1)*.235
  ax.bar(centers,v.mean(0),width=.215,color=c,label=label)
  for u,m in zip(centers,v.mean(0)):
   ax.annotate(f'{m:.2f}',(u,m),xytext=(0,5 if m>=0 else -5),textcoords='offset points',ha='center',va='bottom' if m>=0 else 'top',fontsize=10)
 ax.set_title(['News','PubMed'][i],weight='bold')
 ax.set_xticks([0,1],['Early disruption','Late disruption'])
 ax.margins(y=.15)
 ax.spines[:].set_visible(False)
 ax.axhline(0,color=ink,lw=.8)
 ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
axs[0].set_ylabel('Millinats per predicted token')
fig.legend(*axs[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.79),frameon=False,ncol=3)
fig.text(.05,.055,'Orange plus green gives purple. Positive net loss means worse prediction than uninterrupted training at the same step.',fontsize=10)
fig.savefig('prediction.png',dpi=170)
