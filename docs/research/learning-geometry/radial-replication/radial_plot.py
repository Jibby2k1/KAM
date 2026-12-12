import numpy as np
import matplotlib.pyplot as plt
x=np.load('blocks.npz')['loss'].mean(-1)
fig,(a,b)=plt.subplots(1,2,figsize=(11.2,5.1),gridspec_kw={'width_ratios':[1.05,1]})
fig.subplots_adjust(left=.09,right=.98,top=.73,bottom=.25,wspace=.33)
navy='#172e48';teal='#087569';rust='#ba5129'
fig.text(.04,.91,'Fixed radial attention lowered loss on both holdouts',size=17,weight='bold',color=navy)
fig.text(.04,.834,'Two-layer decoders   /   635,742 parameters each   /   2.46 million training targets   /   Nine paired starts per source',size=10)
a.axhline(0,c=navy,lw=.8)
for i,(n,c) in enumerate(zip(['News','PubMed'],[teal,rust])):
 y=(x[i,:,0,:3]-x[i,:,1,:3])*1000
 a.plot([128,256,512],y.T,color=c,lw=.8,alpha=.19)
 a.plot([128,256,512],y.mean(0),color=c,lw=2.6,marker='o',ms=6,label=n)
 z=x[i,:,1,4:]-x[i,:,1,2:3]
 for k,u in enumerate(z.mean(0)*1000):
  pos=k+(i-.5)*.36
  b.bar(pos,u,width=.33,color=c)
  b.text(pos,u+1.5,f'{u:.1f}',ha='center',color=c,size=9)
a.set_title('Loss saved over dot attention',loc='left',weight='bold',size=12,color=navy)
a.set_ylabel('Millinats per predicted token');a.set_xticks([128,256,512]);a.set_xlabel('Training updates')
b.set_title('Loss added by switching back to dot',loc='left',weight='bold',size=12,color=navy)
b.set_xticks([0,1,2],['Layer 1','Layer 2','Both layers']);b.set_ylim(0,80)
b.set_ylabel('Millinats per predicted token')
for ax in [a,b]:
 ax.grid(axis='y',alpha=.17);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
a.legend(ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(-.13,-.22))
fig.text(.4,.068,'Thin lines show starts. Bars show edits to frozen radial models.',fontsize=10)
fig.savefig('radial.png',dpi=170)
