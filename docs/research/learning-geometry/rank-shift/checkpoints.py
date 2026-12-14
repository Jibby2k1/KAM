import csv
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
r=list(csv.DictReader(open('factorial.csv')))
tests=list(csv.DictReader(open('checkpoint-tests.csv')))
c='#192f48'
fig,axs=plt.subplots(1,3,figsize=(12.8,4.8),gridspec_kw={'width_ratios':[1,1,1.5]})
fig.subplots_adjust(top=.72,bottom=.24,left=.086,right=.965,wspace=.6)
fig.text(.035,.9,'What changed between the first two passes on abstracts?',size=19,color=c,weight='bold')
fig.text(.035,.817,'Slope in millinats per target   /   Positive favors the edit   /   16 paired starts per model',size=12,color=c)
rows=[row for row in r if row['source']=='articles']
data=np.array([[float(row[f's{i:03b}'])*1000 for i in range(8)] for row in rows]).reshape(2,4,2)
bound=abs(data).max()
for i,m in enumerate(['Dot','Radial']):
 a=axs[i]
 a.imshow(data[i],cmap='BrBG',vmin=-bound,vmax=bound,aspect='auto')
 a.set_title(m+' slope',weight='bold',color=c)
 a.set_xticks([0,1],['Head 1','Head 2'])
 a.set_yticks(range(4),['P1 · H1','P1 · H2','P2 · H1','P2 · H2'])
 a.tick_params(length=0,pad=6)
 a.spines[:].set_visible(False)
 for y in range(4):
  for x in range(2):
   v=data[i,y,x]
   a.text(x,y,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>bound*.55 else c,weight='bold')
a=axs[2]
a.axvline(0,color=c,lw=1)
for i,m in enumerate(['dot','radial']):
 for j,k in enumerate(['base','states','readout']):
  t=next(q for q in tests if q['model']==m and q['contrast']==k)
  v,l,h=[1000*float(t[z]) for z in ['mean','low','high']]
  a.errorbar(v,2-j+.1-.2*i,xerr=[[v-l],[h-v]],fmt='o',capsize=4,color=['#00847d','#b2491c'][i],label=m if j==0 else None)
a.set_yticks([2,1,0],['Base P','State H','Head'])
a.set_ylim(-.5,2.5)
a.spines[:].set_visible(False)
a.tick_params(length=0,pad=6)
a.set_title('Change by component',weight='bold',color=c)
a.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.1))
fig.text(.035,.058,'P = base probabilities     H = hidden states     Head = conditional readout     1 and 2 identify training passes.',color=c,size=10)
fig.savefig('cross.png',dpi=180)
