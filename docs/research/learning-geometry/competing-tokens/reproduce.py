from pathlib import Path
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
z=np.load('measurements.npz')
p=z['preference']
np.testing.assert_allclose(p-p[...,:1],z['loss_change'][...,0]-z['loss_change'][...,1],atol=1e-11)
rows=[]
for i,(name,seed) in enumerate([('FineWeb',81944),('PubMed',94720)]):
 r=json.loads(Path(name.lower()+'.json').read_text())
 np.testing.assert_allclose(p[i].mean((1,2)),r['preference'])
 ids=np.random.default_rng(seed).integers(12,size=(20000,12))
 for j,model in enumerate(['Dot','Radial']):
  for k,pick in enumerate([[0,1,2,3],[0,4,5,6]]):
   v=p[i,j].mean(2)
   a,b,c,d=[v[...,h] for h in pick]
   gap=a-d
   diff=b-c
   effects=np.stack([(gap-diff)/2,(gap+diff)/2],-1)
   means=effects.mean((0,1))
   np.testing.assert_allclose(means,r['means'][j][k])
   q=np.stack([gap,diff],-1).mean(0).reshape(12,4,2).mean(1)
   lower=np.quantile(q[ids].mean(1),.0125,axis=0)
   np.testing.assert_allclose(lower[1],r['lower'][j][k][1])
   if i:np.testing.assert_allclose(lower[0],r['gaplo'][j][k])
   assert (diff.mean(1)>0).all() and lower[1]>0
   if i:assert (gap.mean(1)>0).all() and lower[0]>0
   if not k:
    rows.append(effects)
    print(name,model,means.round(5),'alternative share',round(means[1]/means.sum(),4),'lower advantage',round(lower[1],4))
fig,axes=plt.subplots(1,2,figsize=(12.7,5.95),gridspec_kw={'width_ratios':[1,.95]})
fig.subplots_adjust(left=.116,right=.96,bottom=.24,top=.73,wspace=.33)
bg='#fbfaf7';fig.patch.set_facecolor(bg)
fig.text(.04,.89,'What changes when the models disagree?',size=20,weight='bold',color='#132942')
fig.text(.04,.81,'Keeping the model’s own errors shifts the comparison toward the scaled gradient. Both actions use the same errors.',size=11,color='#485971')
for ax in axes:
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7)
a,b=axes
a.set_title('Average contribution',loc='left',weight='bold',pad=12)
b.set_title('Across training',loc='left',weight='bold',pad=12)
colors=['#cf6129','#08736e']
y=np.arange(4);means=np.array(rows).mean((1,2))
for k,label in enumerate(['Target confidence','Competing tokens']):
 left=means[:,0] if k else np.zeros(4)
 a.barh(y,means[:,k],left=left,height=.56,color=colors[k],label=label)
for j,u in enumerate(means):
 a.text(u.sum()+.035,j,f'{100*u[1]/u.sum():.1f}%',va='center',size=11,weight='bold',color=colors[1])
a.set_yticks(y,['FineWeb · dot','FineWeb · radial','PubMed · dot','PubMed · radial'])
a.set_xlim(0,1.65);a.invert_yaxis();a.set_xlabel('Millinats per token')
a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False,fontsize=9)
b.axhline(0,lw=1,color='#888')
for i,name in enumerate(['FineWeb','PubMed']):
 v=np.array(rows[2*i:2*i+2]).reshape(2,9,12,4,2).mean((0,1,3))
 for k in [0,1]:
  b.plot(np.arange(144,512,32),v[:,k],color=colors[k],ls=['-','--'][i],marker=['o','s'][i],ms=4)
b.set_xlabel('Training step');b.set_ylabel('Millinats per token')
fig.text(.57,.065,'Solid lines show FineWeb. Dashed lines show PubMed.',size=10,color='#425570')
fig.text(.04,.015,'Percentages refer to the competing-token share. Each curve averages both architectures, both paths and nine starts.',size=9.5,color='#425570')
fig.savefig('probability.png',dpi=150)
