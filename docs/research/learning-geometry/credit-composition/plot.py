import numpy as np,csv,matplotlib.pyplot as plt
rows=list(csv.DictReader(open('bins.csv')))
fig,axes=plt.subplots(2,2,figsize=(10,6.3),layout='constrained',sharex=True)
for j,(tr,title) in enumerate([('wire','Reuters'),('bill','BillSum')]):
 a,b=axes[:,j]
 a.set_title('Adapted on '+title,fontsize=13,weight='bold')
 for i,(p,label,color) in enumerate([(tr,title,'#24445f'),('ropensci','rOpenSci','#bc5126'),('carpentries','Carpentries','#087f78')]):
  q=[r for r in rows if r['source']==tr and r['panel']==p and r['kind']=='S']
  x=np.arange(5);w=np.array([float(r['share']) for r in q])
  y=np.array([float(r['mix']) for r in q])
  a.bar(x+(i-1)*.25,100*w,.235,color=color,label=label)
  b.plot(x,y,'o-',lw=2,color=color,label=label)
 a.legend(frameon=False,fontsize=9)
 a.set_ylim(0,48);b.set_ylim(-55,62)
 b.axhline(0,color='#777',lw=.85)
 b.set_xticks(x,['0–2','2–4','4–6','6–8','8+'])
 b.set_xlabel('Surprise of next token given previous token (nats)')
 for ax in [a,b]:
  ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
axes[0,0].set_ylabel('Share of targets (%)')
axes[1,0].set_ylabel('Saving vs ordinary training\n(millinats per target)')
fig.suptitle('The spline loses on predictable transitions and gains on surprises',fontsize=15,weight='bold')
fig.savefig('composition.png',dpi=170)
