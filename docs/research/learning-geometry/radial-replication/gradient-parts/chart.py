import numpy as np,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
rows=list(csv.DictReader(open('summary.csv')))
ink='#19334b';teal='#08796b';blue='#365bc1';rust='#b74919'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axs=plt.subplots(1,2,figsize=(12,6.4))
fig.subplots_adjust(left=.09,right=.97,top=.70,bottom=.23,wspace=.3)
fig.text(.028,.915,'Which part of a vocabulary update travels across sources?',weight='bold',fontsize=19)
fig.text(.028,.855,'One step at 2,048 updates. Points show loss saved in millinats per target, averaged over nine starts. Each panel has its own scale.',fontsize=10.5)
items=[('F','Correct pairing',teal),('U','Average over pairings',blue),('M','Marginal errors only',rust)]
fig.legend(handles=[Line2D([],[],marker='o',ls='',label=l,color=c) for k,l,c in items],ncol=3,frameon=False,loc='upper left',bbox_to_anchor=(.013,.824))
for i,tag in enumerate(['same','other']):
 ax=axs[i];ss=[r for r in rows if r['targets']==tag]
 ax.set_title(['Evaluate on the same source','Evaluate on other sources'][i],loc='left',fontsize=13,weight='bold')
 ax.grid(axis='y',color='#e1e9ed')
 for j,(k,label,c) in enumerate(items):
  vals=[float(r[k]) for r in ss]
  x=np.arange(4)+.255*(j-1)
  ax.vlines(x,0,vals,color=c,lw=2)
  ax.scatter(x,vals,color=c,s=55,zorder=3)
  for a,b in zip(x,vals):ax.text(a,b+max(vals)*.022,f'{b:.2f}',ha='center',va='bottom',fontsize=8.5,color=c)
 ax.set_xticks(range(4),['Dot\nA','Dot\nB','Radial\nA','Radial\nB'])
 ax.tick_params(length=0,pad=6)
 ax.set_xlim(-.45,3.45)
 ax.set_ylim(0,[2.99,.5][i])
fig.text(.028,.087,'A and B use separate donor and evaluation windows from the same five sources. The average over pairings is taken before normalizing the step.',fontsize=10)
fig.text(.028,.044,'The marginal update uses only the mean probability error and mean hidden state at each position. It leaves out their covariance.',fontsize=10)
plt.savefig('parts.png',dpi=180)
plt.savefig('/private/tmp/grad-parts-check.png',dpi=85)
