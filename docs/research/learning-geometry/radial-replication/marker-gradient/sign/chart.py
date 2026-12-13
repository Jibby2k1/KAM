import csv,numpy as np
from matplotlib import pyplot as plt
rows=list(csv.DictReader(open('curves.csv')))
fig,axs=plt.subplots(3,2,figsize=(11.5,8.6),sharex=True,sharey='row')
fig.subplots_adjust(left=.115,right=.97,bottom=.125,top=.81,hspace=.15,wspace=.08)
fig.text(.05,.94,'Learning the direction of a useful update',fontsize=20,weight='bold',color='#152b45')
fig.text(.05,.89,'Each point summarizes 16 training batches across nine starts. We subtract the mean gate at every step.',fontsize=11)
for c,m in enumerate(['dot','radial']):
 axs[0,c].set_title(m.title()+' attention',weight='bold')
 for a,label,color in [('L','Detached','#126b66'),('H','Supervised','#b23626')]:
  r=[z for z in rows if z['model']==m and z['arm']==a]
  x=[int(z['end']) for z in r]
  v=lambda k:np.array([float(z[k]) for z in r])
  axs[0,c].plot(x,v('ratio'),color=color,lw=2,label=label)
  axs[0,c].plot(x,v('shift'),color=color,lw=1,ls=':')
  axs[1,c].plot(x,100*(1-v('wrong')),color=color,lw=2)
  axs[1,c].plot(x,100*v('square_ok'),color=color,ls='--',lw=1.8)
  axs[1,c].plot(x,100*v('log_ok'),color=color,ls=':',lw=2)
  axs[2,c].plot(x,v('length'),color=color,lw=2)
 axs[1,c].set_ylim(-5,105)
 axs[2,c].set_xscale('log',base=2)
 axs[2,c].set_xticks([16,64,256,1024,2048],['16','64','256','1024','2048'])
 axs[2,c].set_xlabel('Training updates')
for i,name in enumerate(['Projection ratio','Positive or certified (%)','Added vector length']):axs[i,0].set_ylabel(name)
for ax in axs.flat:
 ax.spines[['top','right']].set_visible(False)
 ax.axvline(256,c='#aaaaaa',lw=.8)
 ax.grid(axis='y',alpha=.18)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.885),ncol=2,frameon=False)
fig.text(.05,.052,'Top · 1 is the exact projection. Dots show shifted probabilities.     Middle · Solid is measured. Dashes use squared error. Dots use log loss.',fontsize=9)
fig.text(.05,.022,'Bottom · Vector length measures scale. Both schedules use the true marker in the forward pass.',fontsize=9)
fig.savefig('certificate.png',dpi=155)
