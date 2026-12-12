from analyze import *
import matplotlib.pyplot as plt
colors=['#1c6889','#b04928']
fig,axs=plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.16,right=.97,bottom=.22,top=.72,wspace=.2)
fig.text(.04,.9,'Which pieces help predict the next token?',weight='bold',fontsize=19,color='#102f43')
fig.text(.04,.815,'Savings relative to the raw decoder, in nats per token. Each marker is a dataset. The bar is the equal-source mean.',fontsize=11)
order=[1,4,2,3,5,6]
for h,ax in enumerate(axs):
 d=stats[h,0,:,0]-stats[h,order,:,0]
 ax.barh(range(6),d.mean(1),color=colors[h],alpha=.23,height=.65)
 for j in range(4):
  ax.scatter(d[:,j],np.arange(6)+(j-1.5)*.12,color=colors[h],marker=['o','s','^','D'][j],s=31,label=panels[j],edgecolors='white',linewidths=.4)
 ax.axvline(0,color='#223844',lw=1)
 ax.set_title(arms[h],color=colors[h],weight='bold')
 ax.set_yticks(range(6),[names[i] for i in order] if h==0 else [])
 ax.invert_yaxis()
 ax.grid(axis='x',alpha=.15)
 ax.spines[['left','right','top']].set_visible(False)
 ax.tick_params(axis='y',length=0)
lo=min(a.get_xlim()[0] for a in axs);hi=max(a.get_xlim()[1] for a in axs)
for a in axs:a.set_xlim(lo,hi)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.06))
fig.text(.04,.035,'Right of zero is better. Nine paired starts per source. Fixed windows include the current piece.',fontsize=10,color='#102f43')
fig.savefig('local.png',dpi=160)
fig.savefig('preview.png',dpi=80)
