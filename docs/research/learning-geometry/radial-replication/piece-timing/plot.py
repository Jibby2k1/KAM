from analyze import *
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(12,5.8))
fig.subplots_adjust(left=.13,right=.975,bottom=.24,top=.70,wspace=.42)
fig.text(.045,.89,'Does the reader mix at the right moment?',weight='bold',fontsize=19,color='#102f43')
fig.text(.045,.805,'Loss saved by mixing on the current trigger instead of one token later. Right of zero favors the current trigger.',fontsize=11)
for h,(arm,color) in enumerate(zip(arms,['#1c6889','#b04928'])):
 d=x[h,:,3,:,:,0]-x[h,:,0,:,:,0]
 est=np.einsum('bs,bf,spf->bp',s,w,d,optimize=True)
 lo,hi=np.quantile(est,[.025/32,1-.025/32],axis=0)
 m=d.mean((0,2))
 u=v[h,...,0].mean(0).sum((1,3))
 event=(u[3]-u[0])/n.sum((0,2))
 y=np.arange(4)+(h-.5)*.32
 axs[0].errorbar(m,y,xerr=[m-lo,hi-m],fmt='o',color=color,capsize=3,label=arm)
 axs[1].barh(y,event,color=color,height=.29)
for k,ax in enumerate(axs):
 ax.set_title(['All positions by source','By event across sources'][k],weight='bold',color='#102f43')
 ax.set_yticks(range(4),panels if not k else ['Both off','Turns off','Turns on','Both on'])
 ax.axvline(0,color='#223844',lw=1)
 ax.invert_yaxis()
 ax.set_xlabel('Nats per target')
 ax.grid(axis='x',alpha=.18)
 ax.spines[['left','right','top']].set_visible(False)
 ax.tick_params(axis='y',length=0)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.06))
fig.text(.045,.035,'Left shows adjusted intervals across nine paired starts and article blocks. Right shows descriptive means with a separate scale.',fontsize=10)
fig.savefig('timing.png',dpi=160)
fig.savefig('preview.png',dpi=78)
