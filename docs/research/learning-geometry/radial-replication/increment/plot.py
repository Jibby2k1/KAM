import csv, numpy as np,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('bins.csv')))
ink='#143044'
fig,axs=plt.subplots(1,2,figsize=(12,6.4),sharey=True)
fig.subplots_adjust(left=.105,right=.97,top=.75,bottom=.24,wspace=.12)
fig.text(.055,.91,'Does moving off the line help predictions?',color=ink,fontsize=21,weight='bold')
fig.text(.055,.845,'Each point groups tokens by distance from the count–dot segment. Positive values favor the full blend.',color=ink,fontsize=12)
for ax,panel,title in zip(axs,['grants','meetings'],['Grant objectives','City meetings']):
 ax.axhline(0,color='#677d87',lw=1)
 for arm,c,m,label in [('dot','#9e4725','^','Add a second dot model'),('radial','#007368','o','Add radial')]:
  data=[r for r in rows if r['panel']==panel and r['candidate']==arm and r['reference']=='2' and r['saving']]
  x=np.array([float(r['residual2']) for r in data]);y=np.array([1000*float(r['saving']) for r in data])
  ax.plot(x,y,color=c,marker=m,ms=8,lw=1.5,label=label,alpha=.88)
 ax.set_title(title,loc='left',color=ink,weight='bold')
 ax.set_xlabel('Mean squared Fisher distance',color=ink)
 if panel=='grants':ax.set_ylabel('Loss saved vs projection (millinats)',color=ink)
 ax.grid(axis='y',color='#dde6e5',alpha=.7)
 ax.spines[:].set_visible(False)
 ax.tick_params(colors=ink,length=0,pad=5)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.082),frameon=False,fontsize=11)
fig.text(.5,.04,'Five groups defined on development data   ·   Two-token counts   ·   Held groups can contain different tokens for each candidate',color=ink,ha='center',fontsize=10)
fig.savefig('split.png',dpi=160)
