import csv
import numpy as np
import matplotlib.pyplot as plt
data=list(csv.DictReader(open('trajectory.csv')))
fig,ax=plt.subplots(2,2,figsize=(11,6.5),sharex=True,sharey='row')
fig.subplots_adjust(left=.09,right=.97,bottom=.19,top=.79,hspace=.15,wspace=.09)
fig.text(.055,.93,'Reading the marker and relying on it',weight='bold',fontsize=20,color='#152b45')
fig.text(.055,.87,'Each curve averages nine starts. The vertical rule marks the switch after update 256.',fontsize=11)
for col,m in enumerate(('dot','radial')):
 ax[0,col].set_title(m.title()+' attention',fontweight='bold')
 for row,(k,label) in enumerate([('brier','Marker squared error'),('offset','Added vector length')]):
  p=ax[row,col]
  for a,color,desc,ls in zip('QWHDR',['#15569a','#db5417','#057e68','#824ca0','#6c7380'],['Predict throughout','True → predict','True throughout','Predict → true','Shuffle → predict'],['-','-','--','--',':']):
   r=[v for v in data if v['model']==m and v['arm']==a]
   p.plot([int(v['through']) for v in r],[float(v[k]) for v in r],ls,color=color,lw=2,label=desc)
  p.set_xscale('log',base=2)
  p.set_xticks([16,64,256,1024,2048],['16','64','256','1024','2048'])
  p.axvline(256,c='#24394a',lw=.9,ls=':')
  p.grid(axis='y',alpha=.22)
  p.spines[['top','right']].set_visible(False)
  if not col:p.set_ylabel(label)
  if not row:p.set_yscale('log')
  else:p.set_xlabel('Training updates')
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.055),ncol=5,frameon=False,fontsize=10)
fig.text(.055,.022,'16-step means before each update. Lower squared error is better. Vector length measures scale, not prediction quality.',fontsize=9)
fig.savefig('trajectory.png',dpi=155)
