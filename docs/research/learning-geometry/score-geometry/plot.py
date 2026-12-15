import matplotlib.pyplot as plt,csv,numpy as np
rows=list(csv.DictReader(open('tests.csv')))
fig,axes=plt.subplots(1,3,figsize=(12.4,5.3),layout='constrained',sharey=True)
for ax,items,title in zip(axes,[[('correct','Subtract shift'),('online','Shared KL'),('point','Pointwise KL')],[('initial','vs initial'),('scale','vs scaled initial')],[('bias','vs bias reset'),('vsCorrect','Shared KL vs corrected')]],['Savings vs ordinary adaptation','After subtracting the shift','Other comparisons']):
 for j,(tag,label) in enumerate(items):
  sub=[r for r in rows if r['contrast']==tag]
  v,l,h=np.array([[float(r[k]) for k in ('saving','lo','hi')] for r in sub]).T
  y=np.arange(6)[::-1]+((len(items)-1)/2-j)*.20
  ax.errorbar(v,y,xerr=[v-l,h-v],color=['#087869','#b65430','#604788'][j],fmt='o',ms=4,capsize=2,label=label)
 ax.axvline(0,color='#4f5866',lw=1)
 ax.spines[['top','right','left']].set_visible(False)
 ax.set_title(title,pad=12,fontsize=11)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False,fontsize=9)
 ax.grid(axis='x',alpha=.12)
 ax.tick_params(axis='y',length=0)
 ax.set_xlabel('← worse       better →')
axes[0].set_yticks(np.arange(6)[::-1],['Reuters → Reuters','Reuters → Swift','Reuters → Julia','BillSum → BillSum','BillSum → Swift','BillSum → Julia'])
fig.suptitle('Updating every layer of a two-block language model\nMillinats saved per target   ·   150 targets per window   ·   separate scales',fontsize=14)
fig.savefig('decoder.png',dpi=170)
