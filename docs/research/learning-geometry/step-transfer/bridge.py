import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=np.load('public.npz')
one=data['one']
path=data['track']
fig,axes=plt.subplots(1,2,figsize=(12.5,5.8))
fig.subplots_adjust(left=.085,right=.975,bottom=.245,top=.733,wspace=.22)
bg='#faf9f6';fig.patch.set_facecolor(bg)
fig.text(.04,.90,'A step that usually wins can still lead to a worse model',size=18,weight='bold',color='#132942')
fig.text(.04,.822,'FineWeb loss saved relative to AdamW, in millinats per token. Positive is better. The panels use different vertical scales.',size=10.5)
for j,ax in enumerate(axes):
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
 ax.axhline(0,color='#5c6771',lw=1)
 ax.set_title(['Replace one update, then reset','Keep replacing updates'][j],loc='left',weight='bold',pad=12)
 ax.set_xlabel(['Step before the intervention','Completed steps'][j])
 for i,(arm,c) in enumerate(zip(['Dot','Radial'],['#13786c','#bd541f'])):
  if j==0:
   x=np.arange(128,512,8);v=one[i]
  else:
   x=np.arange(136,512,16);v=path[i].reshape(9,24,16).mean(-1)
  ax.fill_between(x,v.min(0),v.max(0),color=c,alpha=.11)
  ax.plot(x,v.mean(0),color=c,lw=1.6,ls=['-','--'][i],label=arm)
 ax.set_xticks([128,224,320,416,512])
axes[0].set_ylabel('Loss saved (millinats per token)')
axes[0].legend(frameon=False,ncol=2,loc='upper left')
fig.text(.05,.07,'Left   /   The scaled gradient won 735 of 864 next-batch probes.',size=10,color='#40556a')
fig.text(.54,.07,'Right   /   Means over 16 batches. Bands span the nine starts.',size=10,color='#40556a')
fig.savefig('bridge.png',dpi=160)
