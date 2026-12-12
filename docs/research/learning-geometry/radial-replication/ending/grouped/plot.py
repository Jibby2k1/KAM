import numpy as np,matplotlib.pyplot as plt
f=np.load('aggregate.npz')
z=f['held'].mean(-2)
x=[0,64,128,256,512,1024]
fig,axs=plt.subplots(1,3,figsize=(13,5.5))
fig.subplots_adjust(left=.06,right=.98,top=.7,bottom=.25,wspace=.27)
ink='#142e42'
fig.text(.04,.87,'What changes when four questions stay together?',fontsize=21,weight='bold',color=ink)
fig.text(.04,.79,'Identical examples and exposure. A predictor that ignores the question can score 68.75% overall and 50% on ties.',fontsize=11,color=ink)
for ax,name,data,base in zip(axs,['Training accuracy','Unseen names, tied values','New names, all 16 correct'],[f['fit'][...,0],z[...,5],z[...,2]],[68.75,50,0]):
 for i,ar in enumerate(['Dot','Radial']):
  for j,r in enumerate(['shuffled','grouped']):
   yy=data[i,:,j,:]*100
   c=['#ad512d','#007668'][j]
   ax.plot(x,yy.mean(0),color=c,linestyle=['-','--'][i],marker=['o','x'][i],lw=2,ms=5,label=f'{ar}, {r}')
 ax.set_title(name,color=ink,weight='bold',fontsize=12)
 ax.set_xticks([0,256,512,768,1024]);ax.set_xlabel('Updates')
 ax.axhline(base,ls=':',lw=1.3,color=ink)
 ax.set_ylim(-3,103)
 ax.grid(axis='y',alpha=.25)
 ax.spines[['top','right','left']].set_visible(False)
axs[0].set_ylabel('Percent')
fig.legend(*axs[0].get_legend_handles_labels(),bbox_to_anchor=(.5,.021),loc='lower center',ncol=4,frameon=False)
fig.savefig('groups.png',dpi=160);fig.savefig('thumb.png',dpi=75)
