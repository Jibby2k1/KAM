from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).parent
s=json.loads((root/'combined.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(13,4.8),gridspec_kw={'width_ratios':[1,1.15,1.1]})
fig.subplots_adjust(left=.065,right=.98,top=.76,bottom=.22,wspace=.39)
navy='#253b59';green='#00756d';amber='#b45118'
fig.suptitle('Same starting predictions, different learning paths',x=.04,ha='left',fontsize=19,color=navy,weight='bold')
a,b,c=axes
p=np.array(s['paths']['penalty'])[:,:,:,0,:]*.5
for z in p.transpose(0,2,3,1).reshape(-1,7):a.plot(s['steps'],z,color=green,alpha=.15,lw=1)
a.plot(s['steps'],p.mean((0,2,3)),lw=3,color=green)
a.axhline(.5,color=navy,ls='--',lw=1)
a.set(xticks=[0,128,256,384,512],xlabel='Updates',ylabel='Key penalty coefficient')
a.set_title('Learning from 0.5',loc='left',weight='bold')
names=['C4','arXiv','PubMed']
for j,n in enumerate(names):
 row=s['sources'][n.lower()]
 k=row['crossed']
 for shift,key,col in [(-.14,'initial',amber),(.14,'coordinate',green)]:
  d=k[key]
  b.barh(j+shift,d['mean'],height=.23,color=col)
  b.text(d['mean']+.03,j+shift,f"{d['mean']:.2f}",va='center',color=col,fontsize=10)
 z=-np.array(k['lead']['seeds'])
 for i,v in enumerate(z):
  c.scatter(v,j+(i-4)*.073,s=30,color=green if v>0 else amber,edgecolor='white',linewidth=.4,zorder=2)
 c.scatter(z.mean(),j,color=navy,s=50,marker='D',zorder=3)
b.set_title('Mean savings by source',loc='left',weight='bold')
b.set(xlim=(0,2.25),xlabel='Millibits saved per byte')
c.set_title('Which effect is larger?',loc='left',weight='bold')
c.axvline(0,color=navy,lw=1)
c.set_xlabel('Coordinates minus start (mbit/byte)')
for ax in [b,c]:
 ax.set(yticks=[0,1,2],yticklabels=names,ylim=(2.52,-.52))
for ax in axes:
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y' if ax is a else 'x',alpha=.15)
 ax.tick_params(length=2)
 ax.set_axisbelow(True)
fig.text(.065,.055,'54 head trajectories and their mean',color=green,fontsize=10)
fig.text(.355,.055,'■ Starting function',color=amber,fontsize=10)
fig.text(.48,.055,'■ Coordinates',color=green,fontsize=10)
fig.text(.705,.055,'●  Paired seed     ◆  Mean of nine seeds',color=navy,fontsize=10)
fig.savefig(root/'learning.png',dpi=180)
