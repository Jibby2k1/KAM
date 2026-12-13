from visual import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ink='#1a3047';teal='#027a71';terra='#c34e20';gray='#64788c'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axs=plt.subplots(2,2,figsize=(12,7.9),sharex=True,sharey=True)
fig.subplots_adjust(left=.1,right=.965,top=.79,bottom=.19,hspace=.34,wspace=.15)
fig.text(.04,.933,'Three directions can help one source and hurt another',fontsize=20,weight='bold')
fig.text(.04,.885,'Each point is a source average. The axes split the hidden contribution to starting trust into two additive parts.',fontsize=11)
handles=[Line2D([],[],marker=shape,ls='',color=c,label=l,ms=8) for shape,c,l in [('s',gray,'Fit sources'),('o',terra,'Omitted source'),('D',teal,'After removal')]]
fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.03,.87),frameon=False,ncol=3)
for j,m in enumerate(models):
 for k,s in enumerate(['xsum','arxiv']):
  ax=axs[j,k]
  pick=[r for r in rows if r['model']==m and r['held']==s]
  ax.axvline(0,color='#c6d2db',lw=1)
  ax.axhline(0,color='#c6d2db',lw=1)
  xbounds=[];ybounds=[]
  for name in sources:
   a=np.array([[r['removed'],r['retained']] for r in pick if r['source']==name])
   x,y=a.mean(0)
   if name!=s:
    ax.scatter(*a.T,marker='s',s=13,color=gray,alpha=.22)
    ax.scatter(x,y,marker='s',s=37,color=gray,zorder=4)
    continue
   ax.scatter(*a.T,s=21,color=terra,alpha=.41)
   ax.annotate('',xy=(0,y),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=2,color=teal,shrinkA=5,shrinkB=6))
   ax.scatter(x,y,s=78,color=terra,zorder=5)
   ax.scatter(0,y,marker='D',s=48,color=teal,zorder=5)
  v=next(r['saving'] for r in curves if r['model']==m and r['source']==s and r['fraction']==0)
  ax.set_title(f"{m.capitalize()}   /   {labels[sources.index(s)]} omitted",loc='left',weight='bold')
  ax.set_title(f"{v:+.3f} bits",loc='right',color=teal if v>0 else terra,weight='bold')
  ax.tick_params(length=0)
  if k==0:ax.set_ylabel('Retained log odds')
  if j==1:ax.set_xlabel('Removable log odds')
fig.text(.04,.065,'Faint points show individual starts. Larger points average the nine fits. Arrows remove the centroid component for the omitted source.',fontsize=10)
fig.text(.04,.033,'Savings are per 1,000 scored bytes relative to the intact readout. Each panel uses a separate fit. The coordinates are contributions to a logit.',fontsize=10)
plt.savefig('centroids.png',dpi=175)
plt.savefig('/private/tmp/centroids-check.png',dpi=86)
