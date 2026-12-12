import numpy as np
import matplotlib.pyplot as p
s=np.load('summary.npz')
x=s['blocks'].mean(-1)
g=s['stats']
v=s['edits'].mean(-1)-x[:,2:,2,None]
navy='#162f46';teal='#00796f';rust='#c04d24';blue='#4d61b3'
fig,(a,b)=p.subplots(1,2,figsize=(11.4,5.1),gridspec_kw={'width_ratios':[1,1.3]})
fig.subplots_adjust(left=.08,right=.97,top=.72,bottom=.23,wspace=.32)
fig.text(.04,.91,'Can a query learn when to penalize a large key?',color=navy,size=18,weight='bold')
fig.text(.04,.832,'Held-out news   /   4,096 articles   /   614,400 next-token predictions per start   /   Nine paired starts',size=10.5)
for i,(n,c) in enumerate(zip(['Dot','Fixed radial','Projection','Signed cost'],[navy,rust,blue,teal])):
 a.plot([128,256,512],np.exp(x[:,i].mean(0)),marker='o',color=c,label=n,lw=2)
a.set_title('Perplexity during training',loc='left',color=navy,weight='bold',size=12)
a.set_xticks([128,256,512]);a.set_xlabel('Updates')
a.legend(frameon=False,ncol=2,fontsize=8)
b.axvline(0,color=navy,lw=.9)
for i,u in enumerate([x[:,0,2]-x[:,3,2],x[:,1,2]-x[:,3,2],x[:,2,2]-x[:,3,2],v[:,1,0],v[:,1,1]]):
 c=[navy,rust,blue,teal,teal][i]
 b.scatter(1000*u,4-i+np.linspace(-.14,.14,9),color=c,s=20,alpha=.48,lw=0)
 b.scatter(1000*u.mean(),4-i,color=c,s=65,marker='D',edgecolor='white',lw=.8)
b.set_yticks(range(5),['Mean gate','Zero gate','Projection','Fixed radial','Dot'])
b.set_title('Loss saved by the signed cost at 512 updates',loc='left',size=11,weight='bold',color=navy)
b.set_xlabel('Millinats per token   ·   positive favors signed cost')
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5);ax.grid(axis='y',alpha=.17)
fig.text(.04,.04,'Dots show starts and diamonds show means. Zero and mean gates edit the trained model without retraining.',size=10)
fig.savefig('cost.png',dpi=165)
fig,axs=p.subplots(1,2,figsize=(10.7,4.5),sharey=True)
fig.subplots_adjust(left=.10,right=.97,top=.72,bottom=.24,wspace=.09)
fig.text(.04,.9,'How the six attention heads use the gate',size=17,color=navy,weight='bold')
fig.text(.04,.82,'Signed cost   /   Positive gates penalize larger keys. Negative gates reward them.',size=10)
for i,ax in enumerate(axs):
 ax.axhline(0,lw=.9,color=navy)
 for j,c in enumerate([teal,blue,rust]):
  u=g[:,1,:,i,j,0]
  ax.plot(np.arange(8),u.T,color=c,alpha=.15,lw=.7)
  ax.plot(np.arange(8),u.mean(0),color=c,lw=2,marker='o',ms=4,label=f'Head {j+1}')
 ax.set_xticks(range(8),[0,16,32,64,128,256,384,512])
 ax.set_title(f'Layer {i+1}',loc='left',weight='bold',color=navy,size=12)
 ax.tick_params(length=0,pad=5);ax.spines[:].set_visible(False)
axs[0].set_ylabel('Mean gate')
axs[0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(-.15,-.14))
fig.text(.485,.073,'Updates   /   Faint lines show individual starts.',size=9)
fig.savefig('gates.png',dpi=165)
