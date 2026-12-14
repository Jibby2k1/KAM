"""Compare calibration on development and fresh journals."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((root/(name+'.csv')).open()))
scale=read('path-scales')
scores=read('journal-scores')
ink='#172e47'
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,6))
fig.subplots_adjust(left=.075,right=.97,bottom=.24,top=.73,wspace=.46)
fig.text(.04,.90,'How much does confidence change the score?',fontsize=21,weight='bold',color=ink)
fig.text(.04,.824,'Development checkpoints and an independent journal test  /  16 paired starts per attention rule',fontsize=12,color=ink)
ax.set_title('Fitted multiplier during training',loc='left',color=ink,pad=12,fontsize=14)
bx.set_title('Perplexity on fresh papers',loc='left',color=ink,pad=12,fontsize=14)
for j,(m,mk) in enumerate([('dot','o'),('radial','D')]):
 for a,label,col in [('H','Hard','#4b628a'),('G','Unigram','#b75126'),('S','Transition','#0b7968')]:
  steps=[32,128,256,512]
  y=[[float(r['beta']) for r in scale if r['arm']==a and int(r['updates'])==s and r['model']==m] for s in steps]
  assert all(len(k)==1 for k in y)
  ax.plot(steps,np.mean(y,1),marker=mk,ls=['-','--'][j],ms=5,color=col,lw=1.8,label=label if j==0 else None)
 for i,(a,col) in enumerate([('H','#4b628a'),('G','#b75126'),('S','#0b7968'),('U','#9373a7')]):
  x={r['arm'][1:]:float(r['ppl']) for r in scores if r['model']==m and r['arm'][0]==a and r['inference']=='plain'}
  y=3-i+.135-.27*j
  bx.plot([x['raw'],x['fit']],[y,y],color=col,lw=1.5)
  for k in ('raw','fit'):
   bx.scatter(x[k],y,marker=mk,facecolor='white' if k=='raw' else col,edgecolor=col,s=58,zorder=3)
ax.axhline(1,color='#a1a9b4',ls=':',lw=1)
ax.set_xticks(steps);ax.set_xlabel('Training updates',color=ink)
ax.legend(frameon=False,fontsize=10,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02))
ax.margins(y=.25)
bx.set_yticks(range(4),['Uniform','Transition','Unigram','Hard'])
bx.set_xlabel('Lower perplexity is better',color=ink)
bx.set_ylim(-.6,3.6)
for a in [ax,bx]:
 a.spines[:].set_visible(False);a.grid(axis='x',color='#e2e8ed');a.set_axisbelow(True);a.tick_params(length=0,pad=6,labelcolor=ink)
fig.text(.04,.09,'Circles represent dot attention and diamonds represent radial. On the right, open markers show raw scores and filled markers show fitted scores.',size=10,color=ink)
fig.text(.04,.045,'Left   Fitted on 128 development papers.    Right   Fitted on all 256 development papers. No inference table in either plot.',size=10,color=ink)
fig.savefig(root/'temperature.png',dpi=175)
