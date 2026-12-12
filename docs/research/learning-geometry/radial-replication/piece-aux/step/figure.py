import csv,numpy as np
from matplotlib import pyplot as plt
r=list(csv.DictReader(open('observations.csv')))
fig,axes=plt.subplots(1,2,figsize=(12,5.6),dpi=160)
bg='#faf9f5';ink='#183447'
fig.patch.set_facecolor(bg)
fig.text(.05,.923,'What does gradient alignment predict about a single update?',fontsize=17,color=ink,weight='bold')
fig.text(.05,.857,'Each point compares two steps from identical AdamW state. Positive vertical values mean the extra loss helped.',fontsize=10.6,color=ink)
for ax,k,title in zip(axes,['finite','next_finite'],['On the batch used for the update','On the next training batch']):
 ax.set_facecolor(bg);ax.set_axisbelow(True)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,labelcolor=ink)
 ax.set_title(title,loc='left',weight='bold',fontsize=12,color=ink,pad=12)
 ax.set_xlabel('Cosine at the first block',color=ink)
 ax.set_ylabel('Loss saved (millinats per target)',color=ink)
 ax.axhline(0,color='#81909a',lw=1);ax.axvline(0,color='#81909a',lw=1)
 for arm,marker,color,name in zip('TRE',['o','s','^'],['#00796b','#bb4c20','#7051a2'],['Timing','Shuffled','Token priority']):
  data=[q for q in r if q['arm']==arm]
  x=np.array([float(q['cos']) for q in data]);y=np.array([-1000*float(q[k]) for q in data])
  ax.scatter(x,y,color=color,marker=marker,edgecolor=bg,lw=.5,s=35,alpha=.8,label=name)
 ax.ticklabel_format(axis='both',style='plain',useOffset=False)
fig.subplots_adjust(left=.105,right=.96,top=.746,bottom=.24,wspace=.32)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.043))
fig.text(.5,.018,'108 paired edits across two decoders, three starts, three labels and six updates. Points within a training run are dependent.',ha='center',color=ink,fontsize=9)
fig.savefig('steps.png')
