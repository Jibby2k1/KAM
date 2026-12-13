import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
data=list(csv.DictReader(open('tests.csv')))
ink='#15334a';green='#007969';red='#b64c24';bg='#fcfbf7'
fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
fig.subplots_adjust(left=.12,right=.97,top=.73,bottom=.21,wspace=.17)
fig.set_facecolor(bg)
fig.text(.045,.89,'What changed the predictions?',color=ink,size=21,weight='bold')
fig.text(.045,.805,'Savings in millinats per token    /    Intervals adjusted across 80 comparisons    /    Positive values favor the change',color=ink,size=12)
names=['Reuters','Reviews','XSum','arXiv','C4']
for ax,key,title in zip(axes,['Smooth','Weight','FullDouble'],['Stronger smoothing','Refitting the neural share','Full vs. local attention']):
 ax.set_facecolor(bg);ax.axvline(0,color=ink,alpha=.45,lw=1)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,colors=ink)
 ax.set_title(title,pad=12,color=ink,fontsize=13)
 ax.grid(axis='x',alpha=.16)
 for j,(m,c) in enumerate([('dot',green),('radial',red)]):
  z=np.array([[float(r[k])*1000 for k in ['lo','saving','hi']] for r in data if r['model']==m and r['test']==key])
  l,x,h=z.T
  ax.errorbar(x,np.arange(5)+(j-.5)*.25,xerr=[x-l,h-x],fmt=['o','^'][j],capsize=3,color=c,label=m)
 ax.set_yticks(range(5),names)
axes[0].invert_yaxis()
axes[0].legend(loc='upper left',bbox_to_anchor=(-.2,-.14),ncol=2,frameon=False)
fig.text(.29,.072,'The first two panels average both orders of change. The third holds the table and weight fixed.',color=ink,size=10)
fig.savefig('cross.png',dpi=155)
