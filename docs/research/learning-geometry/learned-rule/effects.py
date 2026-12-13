"""Run with Python, NumPy and Matplotlib in this directory."""
import csv, numpy as np, matplotlib.pyplot as plt
with open('tests.csv') as f:
 r={(x['panel'],x['endpoint'],x['test']):x for x in csv.DictReader(f)}
assert len(r)==48
fig,axs=plt.subplots(1,2,figsize=(11,4.65),sharey=True)
cases=[('books','dot'),('books','radial'),('abstracts','dot'),('abstracts','radial')]
for j,ax in enumerate(axs):
 ax.axvline(0,color='#374860',lw=1)
 ax.grid(axis='x',alpha=.15)
 ax.spines[['left','top','right']].set_visible(False)
 for m,(name,label,c) in enumerate([
    [('P_vs_T','vs learned temperature','#016677'),('P_vs_F','vs fixed rule','#ae4322')],
    [('P_vs_reset','Benefit of final settings','#016677'),('P_reset_vs_F','Benefit after reset','#ae4322')]][j]):
  rows=[r[p,e,name] for p,e in cases]
  y=np.arange(3,-1,-1)+.13-.26*m
  v,lo,hi=1000*np.array([[float(x[u]) for x in rows] for u in ['saving','lo','hi']])
  ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt=['o','s'][m],color=c,label=label,capsize=3,lw=1.8,ms=6)
 ax.set_yticks(range(3,-1,-1),['Books · dot','Books · radial','Abstracts · dot','Abstracts · radial'])
 ax.set_ylim(-.45,3.45)
 ax.set_title(['Did learning a penalty help?','What changed during training?'][j],loc='left',weight='bold')
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,ncol=1,fontsize=10)
 ax.set_xlabel('Millinats saved per target →')
for p,e in cases:
 get=lambda k:float(r[p,e,k]['saving'])
 assert abs(get('P_vs_reset')+get('P_reset_vs_F')-get('P_vs_F'))<1e-12
fig.tight_layout()
fig.savefig('effects.png',dpi=180)
