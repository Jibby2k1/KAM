import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
rows=list(csv.DictReader(open('scores.csv')))
ink='#193349';green='#007969';red='#b64c24';bg='#fcfbf7'
fig,axes=plt.subplots(1,2,figsize=(11,5.5),sharey=True)
fig.subplots_adjust(left=.12,right=.96,top=.69,bottom=.24,wspace=.12)
fig.set_facecolor(bg)
fig.text(.04,.89,'How much should a new article change the forecast?',color=ink,size=18,weight='bold')
fig.text(.04,.806,'One quarter of the move toward the article’s own weight. Savings over the pooled baseline in millinats per target.',color=ink,size=11)
for ax,a,label in zip(axes,['L','F'],['Full attention','Local attention']):
 ax.set_facecolor(bg);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,colors=ink)
 ax.axvline(0,color=ink,alpha=.55,lw=.9)
 ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
 ax.set_title(label,pad=13,color=ink,size=13)
 ax.set_yticks(range(5),['Reuters','Reviews','XSum','arXiv','C4'])
 for j,(m,c) in enumerate([('dot',green),('radial',red)]):
  v=[r for r in rows if r['model']==m and r['arm']==a]
  t=np.array([float(r['slope'])*250 for r in v])
  x=np.array([(float(r['pool'])-float(r['partial']))*1000 for r in v])
  y=np.arange(5)+(j-.5)*.25
  ax.hlines(y,x,t,color=c)
  ax.scatter(t,y,s=48,facecolor=bg,edgecolor=c,label=m+' linear estimate')
  ax.scatter(x,y,s=48,color=c,label=m+' realized')
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,.065),frameon=False)
fig.text(.04,.03,'Open to solid shows the exact cost of curvature. Each calibration group and each evaluation group contains 32 distinct articles.',color=ink,size=9)
fig.savefig('direction.png',dpi=150)
