import matplotlib.pyplot as plt
import numpy as np
from analyze import results
items=list(results())
ink='#193146'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(12,6),sharey=True)
fig.subplots_adjust(left=.13,right=.96,top=.72,bottom=.19,wspace=.14)
fig.text(.05,.905,'What changes when we mix the training text?',fontsize=19,weight='bold')
fig.text(.05,.84,'Perplexity on new documents   /   Log scale   /   Lower values mean better predictions',fontsize=11)
for k,ax in enumerate(axs):
 ax.set_title(['Dot attention','Radial attention'][k],weight='bold')
 ax.set_xscale('log')
 for j,(_, (ppl,_,_)) in enumerate(items):
  for s,name,c in [(0,'News','#315a94'),(1,'PubMed','#c85d27'),(2,'Mixed','#008373')]:
   y=3-j+(1-s)*.21
   a,b=ppl[s,k,:2]
   ax.plot([a,b],[y,y],lw=2,color=c,alpha=.7)
   ax.scatter(a,y,marker='o',edgecolor=c,facecolor='white',lw=1.7,s=62,zorder=3)
   ax.scatter(b,y,marker='d',color=c,s=37,zorder=4)
 ax.set_yticks([3,2,1,0],['XSum','BillSum','arXiv','C4'])
 ax.margins(x=.12,y=.11)
 ax.spines[:].set_visible(False)
 ax.set_axisbelow(True);ax.grid(axis='x',which='both',alpha=.2)
 ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_:f'{x:,.0f}'))
from matplotlib.lines import Line2D
handles=[Line2D([0],[0],lw=3,color=c,label=s) for s,c in zip(['News','PubMed','Mixed'],['#315a94','#c85d27','#008373'])]
handles+=[Line2D([0],[0],ls='',marker='o',mfc='white',mec=ink,label='Original'),Line2D([0],[0],ls='',marker='d',color=ink,label='Prefix mixture')]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.79),frameon=False,ncol=5)
fig.text(.05,.055,'Each line connects the same model before and after adjusting capitalization probabilities. Each fit saw 4,915,200 training targets.',fontsize=10)
fig.savefig('online.png',dpi=175)
