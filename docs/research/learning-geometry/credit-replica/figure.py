import matplotlib.pyplot as plt,csv,numpy as np
rows=list(csv.DictReader(open('tests.csv')))
fig,axes=plt.subplots(1,3,figsize=(13.2,5),layout='constrained',sharey=True)
for ax,key,title in zip(axes,['adapt','bias','initial'],['vs ordinary adaptation','vs undoing just the bias update','vs skipping adaptation']):
 for n,(k,label,col) in enumerate([('C','Staged spline','#087864'),('D','Additive','#ba562d')]):
  sub=[r for r in rows if r['contrast']==k+key]
  v,l,h,x,y=np.array([[float(r[q]) for q in ['saving','lo','hi','half0','half1']] for r in sub]).T
  pos=np.arange(4)[::-1]+(.5-n)*.26
  ax.errorbar(v,pos,xerr=[v-l,h-v],fmt='o',color=col,label=label,ms=5,capsize=2)
  for z in (x,y):ax.plot(z,pos-.075,'|',ms=5,color=col)
 ax.axvline(0,color='#394a58',lw=1)
 ax.spines[['top','left','right']].set_visible(False)
 ax.tick_params(axis='y',length=0)
 ax.grid(axis='x',alpha=.14)
 ax.set_title(title,pad=13,fontsize=12)
 ax.set_xlabel('← worse       better →')
axes[0].set_yticks(np.arange(4)[::-1],['Reuters → Swift','Reuters → Julia','BillSum → Swift','BillSum → Julia'])
axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,ncol=2)
fig.suptitle('Subtracting the average change in token scores\nMillinats saved per target   ·   ticks show the two training halves   ·   separate scales',fontsize=14)
fig.savefig('replication.png',dpi=180)
