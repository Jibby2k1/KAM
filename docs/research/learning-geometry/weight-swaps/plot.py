import numpy as np,matplotlib.pyplot as plt,csv
def values(name,mode,p):
 rows=list(csv.DictReader(open(name+'.csv')))
 return np.array([[[float(r[k]) for k in ['penalty','KL','residual']] for r in rows if r['mode']==mode and r['source']==p and r['pair']==pair] for pair in ['AI','AD','ID']])
fig,axes=plt.subplots(1,3,figsize=(11.5,4.65),sharey=True)
fig.subplots_adjust(left=.08,right=.98,top=.72,bottom=.24,wspace=.18)
fig.text(.045,.89,'What remains when swaps move predictions equally?',size=19,weight='bold',color='#173449')
fig.text(.045,.805,'Reuters news    /    two-way loss cost in millinats per token    /    higher means worse',color='#455e6b',size=12)
for ax,(name,mode,title) in zip(axes,[('scores','full','Full swap'),('scores','matched','Matched on training text'),('coin_scores','expected','Matched at each prefix')]):
 v=values(name,mode,'wire')
 ax.axhline(0,color='#446175',lw=.7)
 ax.bar(range(3),v[:,:,0].mean(1),color=['#007b71','#5478a0','#995632'],width=.64)
 for j,(cost,kl,_) in enumerate(v.mean(1)):
  ax.text(j,cost+.036,f'{cost:.3f}',ha='center',size=11,weight='bold')
  ax.plot([j-.32,j+.32],[kl,kl],color='#142334',lw=2.4)
 ax.set_xticks([0,1,2],['S + L','L + D','S + D']);ax.tick_params(length=0,pad=5)
 ax.spines[:].set_visible(False);ax.set_ylim(0,1)
 ax.set_title(title,weight='bold',size=12)
fig.text(.045,.11,'S = temporary spline      L = temporary linear      D = plain dot      Dark lines = prediction movement (KL)',size=11,color='#334c5f')
fig.text(.045,.035,'Three paired starts. The final comparison averages a randomized full swap and no swap at a shared expected KL.',size=10,color='#506977')
fig.savefig('movement.png',dpi=170)
