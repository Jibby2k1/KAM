import csv,numpy as np,matplotlib.pyplot as plt
g=list(csv.DictReader(open('geometry.csv')))
rows=list(csv.DictReader(open('gates.csv')))
fig,axes=plt.subplots(1,3,figsize=(12,5.7),gridspec_kw={'width_ratios':[.88,.88,1.42]})
fig.subplots_adjust(left=.108,bottom=.24,top=.745,right=.973,wspace=.22)
ink='#193246';colors=['#08796f','#be572e']
fig.text(.04,.9,'How often does a token encounter a moving boundary?',weight='bold',size=18,color=ink)
fig.text(.04,.82,'Block 1',color=colors[0],weight='bold',size=12)
fig.text(.135,.82,'Block 2',color=colors[1],weight='bold',size=12)
fig.text(.245,.82,'A token encounters 96 features per block. A single crossing counts for the middle panel.',size=11)
for i,(ax,title) in enumerate(zip(axes,['Features crossing','Tokens with a crossing','Does the midpoint help?'])):
 ax.set_title(title,color=ink,weight='bold',pad=12)
 for y,p in enumerate(['kube','abstract','bill','wire']):
  if y%2:ax.axhspan(y-.5,y+.5,color='#f2f6f8')
  for j,k in enumerate(['ON','OC','PN','PC']):
   u=y+.285-j*.19
   if i<2:
    v=[float(r[['feature_fraction','token_fraction'][i]])*100 for r in g if (r['panel'],r['arm'])==(p,k)]
    ax.plot(v,[u,u],color='#a5b5b9',lw=1)
    for b in [0,1]:ax.plot(v[b],u,'os'[b],color=colors[b],ms=4.1)
   else:
    r,=[r for r in rows if (r['panel'],r['arm'],r['test'])==(p,k,'both')]
    l,x,h=[float(r[t])*1e6 for t in ['low','gain','high']]
    ax.plot([l,h],[u,u],c='#7268ac',lw=1.35);ax.plot(x,u,'o',ms=4.4,color='#49378a')
 ax.set_ylim(-.5,3.5)
 ax.set_yticks(range(4),['Kubernetes','Europe PMC','BillSum','Reuters'] if not i else ['']*4)
 if i==2:ax.axvline(0,c='#708090',lw=1)
 else:ax.set_xlim(left=0)
 ax.set_xlabel(['% of individual features','% of token positions','Loss saved per target (millionths of a nat)'][i],labelpad=8)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
fig.text(.04,.098,'Within each source, top to bottom: random original, random centered, diagonal original, diagonal centered.',size=10)
fig.text(.04,.049,'Right: endpoint mixture minus midpoint with both blocks changed. Intervals account for all 192 comparisons.',size=10)
fig.savefig('crossing.png',dpi=175)
