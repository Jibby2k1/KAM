import numpy as np
import matplotlib.pyplot as plt
r=np.load('aggregate.npz');z=r['sums'].sum(-2)/r['counts'].sum(-1)[...,None]
ink='#132e42'
fig,axs=plt.subplots(1,3,figsize=(13,5.5))
fig.subplots_adjust(left=.084,right=.98,top=.70,bottom=.24,wspace=.27)
fig.text(.04,.87,'Does a summary of recent pieces help predict the next token?',fontsize=19,color=ink,weight='bold')
fig.text(.04,.785,'Positive values favor pooling. Circles show averages. Smaller marks show the nine paired starts per decoder.',color=ink,fontsize=11)
for a,k,label in zip(axs,[0,1,3],['Every token','Eligible positions','Repeated fragments']):
 for i,c in enumerate(['#17658a','#b85022']):
  d=1000*(z[i,:,0,:,k,0]-z[i,:,1,:,k,0])
  x=np.arange(4)+i*.29
  a.scatter(d.ravel(),(x[None,:]+np.linspace(-.08,.08,9)[:,None]).ravel(),marker='|',s=22,color=c,alpha=.55)
  a.scatter(d.mean(0),x,color=c,edgecolor='white',linewidth=.8,s=58,label=['Dot','Radial'][i])
 a.axvline(0,lw=1,color=ink,linestyle=':')
 a.set_yticks(np.arange(4)+.145,['News','PubMed','XSum','arXiv'] if k==0 else [])
 a.set_title(label,weight='bold',color=ink)
 a.invert_yaxis();a.set_xlabel('Loss saved (millinats per token)')
 a.spines[['top','right','left']].set_visible(False)
 a.grid(axis='x',alpha=.2)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.086),ncol=2,frameon=False)
fig.text(.04,.04,'Same tokenizer and 4,915,200 training targets per model. The repeated subset requires an earlier occurrence at least 16 positions away.',color=ink,fontsize=10)
fig.savefig('pieces.png',dpi=160);fig.savefig('preview.png',dpi=74)
