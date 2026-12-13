import csv
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
tests=list(csv.DictReader(open('tests.csv')))
ink='#142f42';teal='#007e78';red='#c2532b';gray='#566c7e'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(2,2,figsize=(12,8))
fig.subplots_adjust(left=.18,right=.97,top=.80,bottom=.16,hspace=.47,wspace=.28)
fig.text(.04,.936,'Can the first 32 tokens predict which expert to trust?',fontsize=20,weight='bold')
fig.text(.04,.884,'Left, savings from using hidden states in the starting weight. Right, how those weights move after seeing the next 119 tokens.',fontsize=10.5)
handles=[Line2D([],[],color=c,marker='o',label=l) for c,l in [(teal,'Dot'),(red,'Radial')]]
fig.legend(handles=handles,ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(.977,.862))
for i,source in enumerate(['ACL','Wikipedia']):
 ax,bx=axes[i]
 ax.axvline(0,color=gray,lw=1)
 ax.set_yticks(range(5),['Learned constant','Rare count','Count + evidence','Shuffled state fit','Carry prefix evidence'])
 ax.invert_yaxis();ax.set_title(source+'   /   bits saved per 1,000 bytes',loc='left',weight='bold')
 ax.grid(axis='y',color='#ebeef2')
 bx.set_title(source+'   /   trust in the centered expert',loc='left',weight='bold')
 bx.plot([0,1],[0,1],ls='--',color=gray,lw=1)
 for j,(m,col) in enumerate([('dot',teal),('radial',red)]):
  for k,row in enumerate(t for t in tests if t['source']==source and t['model']==m):
   y=k+.24*j-.12
   ax.hlines(y,float(row['lo']),float(row['hi']),color=col,lw=2)
   ax.scatter(float(row['estimate']),y,color=col,s=28,zorder=4)
  points=[]
  for seed in range(46101,46110):
   name=f'{m}-{seed}-C.npz'
   with np.load('selected/'+name) as f,np.load('held/held-'+name) as h:
    d=h[f'prefix{i}'];x=d[:,:194].copy();x[:,0]=np.log1p(x[:,0])
    z=f['H'][0]+((x-f['mean'])/f['scale']).clip(-6,6)@f['H'][1:]
    pos=np.argsort(z)
    points.append([[expit(z[k]).mean(),expit(z[k]+d[k,195]-d[k,1]).mean()] for k in np.array_split(pos,8)])
  u,v=np.mean(points,0).T
  bx.plot(u,v,color=col,marker='o',ms=5,lw=1.7,alpha=.85)
 bx.set_xlim(-.02,1.02);bx.set_ylim(-.02,1.02)
 for a in [bx.xaxis,bx.yaxis]:a.set_major_formatter(PercentFormatter(1))
 bx.set_ylabel('After suffix')
 for a in (ax,bx):a.tick_params(length=0,pad=5)
axes[1,1].set_xlabel('Starting weight from prefix')
fig.text(.04,.056,'Intervals adjust for 20 comparisons. Each point at right averages one eighth of the windows ranked by starting weight within each fit.',fontsize=9.5)
fig.text(.04,.03,'Above the diagonal, observed outcomes shifted trust toward the centered predictor. This measures a change in belief, not ground-truth reliability.',fontsize=9.5)
plt.savefig('prefix.png',dpi=170)
plt.savefig('/private/tmp/kam-prefix-review.png',dpi=85)
