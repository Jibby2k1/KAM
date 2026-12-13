import csv
import numpy as np
import matplotlib.pyplot as plt
def read(f):return list(csv.DictReader(open(f+'.csv')))
scores=read('scores');tests=read('tests')
assert len(scores)==72 and len(tests)==44
cases=[(m,s) for m in ['dot','radial'] for s in ['XSum','arXiv']]
order='FLSCPEQT'
names=['Input marker','Late true bit','Shuffled','Constant','Predicted','Token control','Predicted + supervision','Supervision only']
bg='#fbfaf6';ink='#19354d'
fig,axes=plt.subplots(1,4,figsize=(13.8,6.6),dpi=150)
fig.patch.set_facecolor(bg)
for i,(m,s) in enumerate(cases):
 ax=axes[i];ax.set_facecolor(bg);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,labelcolor=ink)
 ax.set_title(m.title()+' · '+s,loc='center',weight='bold',fontsize=12,color=ink)
 ax.axvline(0,color=ink,lw=.8,alpha=.6)
 ax.set_yticks(range(len(order)),names if not i else [])
 ax.set_ylim(len(order)-.5,-.5)
 by={r['arm']:float(r['nll']) for r in scores if r['model']==m and r['source']==s and r['step']=='2048'}
 for j,a in enumerate(order):
  v=1000*(by['B']-by[a])
  c='#b75821' if a in 'FL' else '#06786e' if a in 'PQ' else '#546985'
  if a in 'LPQ':
   r,=[r for r in tests if r['model']==m and r['source']==s and r['candidate']==a and r['control']=='B']
   np.testing.assert_allclose(float(r['saving'])*1000,v,atol=1e-8)
   ax.plot([float(r[key])*1000 for key in ['lo','hi']],[j,j],color=c,lw=1.35)
   ax.scatter(v,j,facecolor=c if r['passed']=='True' else bg,edgecolor=c,zorder=4,s=40)
  else:ax.scatter(v,j,c=c,s=25,marker='D')
l=min(ax.get_xlim()[0] for ax in axes);h=max(ax.get_xlim()[1] for ax in axes)
for ax in axes:ax.set_xlim(l,h)
fig.text(.06,.928,'Can the decoder use its own prediction of the marker?',fontsize=18.5,color=ink,weight='bold')
fig.text(.06,.87,'Savings versus baseline at the final checkpoint. Positive favors the added feature. One point per condition across nine starts.',color=ink,fontsize=11)
fig.text(.42,.10,'Next-token loss saved (millinats)',color=ink)
fig.text(.06,.035,'Circles show planned baseline contrasts with adjusted intervals. Filled circles pass that comparison. Diamonds are reference means.',color=ink,fontsize=10)
fig.subplots_adjust(left=.197,right=.978,bottom=.195,top=.76,wspace=.18)
fig.savefig('effects.png')
