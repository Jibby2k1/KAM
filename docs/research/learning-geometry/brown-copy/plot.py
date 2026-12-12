import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=json.load(open('summary.json'))['panels']
fig,(a,b)=plt.subplots(1,2,figsize=(11.9,5.3))
fig.subplots_adjust(top=.73,bottom=.27,left=.09,right=.95,wspace=.43)
fig.text(.045,.9,'Does the decoder know when to copy?',fontsize=19,color='#132f49',weight='bold')
fig.text(.045,.82,'Brown corpus   /   500 files   /   15 categories   /   2,000 windows   /   Identical underlying bytes',color='#445e74',fontsize=11)
for ax in (a,b):
 for sp in ax.spines.values():sp.set_visible(False)
 ax.tick_params(length=0,pad=6)
 ax.grid(axis='x',color='#dce5ee');ax.set_axisbelow(True)
 ax.set_ylim(3.55,-.55)
 ax.set_yticks(range(4),['Original dot','Original radial','Free dot','Free radial'])
for i,k in enumerate(['Wdot','Wradial','Fdot','Fradial']):
 for ax,key,c in [(a,'raw-joint','#116e74'),(b,'explicit-union','#b34d24')]:
  x=r[k][key]
  ax.plot(np.array(x['interval'])*1000,[i,i],lw=2,color=c)
  ax.scatter(1000*x['gain'],i,color=c,s=60)
  ax.set_xlabel('Millibits saved per byte',labelpad=8)
a.set_title('Adding the jointly trained pointer',pad=13)
b.set_title('Adding state to visible features',pad=13)
a.axvline(0,color='#96aab9',lw=1);b.axvline(0,color='#96aab9',lw=1)
fig.text(.045,.09,'The right panel holds the decoder fixed. Whiskers show adjusted whole-file intervals for three paired training seeds.',fontsize=10,color='#445e74')
fig.text(.045,.04,'Free denotes a tokenizer that allows merges across whitespace. Positive savings favor the added component.',fontsize=10,color='#445e74')
fig.savefig('brown.png',dpi=120)
