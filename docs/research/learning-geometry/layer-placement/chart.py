import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(n):return list(csv.DictReader(open(n+'.csv')))
g=read('gates');m=read('means')
def gate(p,a,k):
 r,=[r for r in g if (r['panel'],r['axis'],r['test'])==(p,a,k)]
 return np.array([float(r[v]) for v in ('mnat','low','high','sign')])
panels=['wire','bill','abstract','kube']
names=['Reuters','BillSum','Europe PMC','Kubernetes']
ink='#122b42';paper='#faf9f5';blue='#27669e';red='#bf4d26';green='#007667'
def setup(title,sub):
 f,axes=plt.subplots(1,4,figsize=(14,6),facecolor=paper,sharey=True)
 f.subplots_adjust(left=.12,right=.98,top=.71,bottom=.245,wspace=.16)
 f.text(.045,.892,title,color=ink,size=21,weight='bold')
 f.text(.045,.817,sub,color=ink,size=12)
 for ax,n in zip(axes,names):
  ax.set_facecolor('none')
  ax.spines[['top','right','left']].set_visible(False)
  ax.tick_params(length=0,pad=7)
  ax.set_title(n,weight='bold',color=ink,pad=12)
 return f,axes
f,axes=setup('Does a correction work better in its original layer?','Changes in next-token loss when one layer receives a replacement. Right of zero means the replacement made predictions worse.')
for ax,p in zip(axes,panels):
 ax.axvline(0,color='#8497a5',lw=1)
 for i,k in enumerate(['S1-G','R1-G','S1-R1','S2-G','R2-G','S2-R2']):
  for a,dy,marker in [('O',.12,'o'),('P',-.12,'s')]:
   y=5-i+dy;v,l,h,s=gate(p,a,k)
   c=blue if i%3==0 else (green if i%3==1 else red)
   ax.plot([l,h],[y,y],color=c,lw=1.6)
   ax.scatter(v,y,marker=marker,facecolor=c if s else paper,edgecolor=c,s=27,zorder=3)
 ax.axhline(2.5,color='#c8cfd4',lw=1)
 ax.set(ylim=(-.6,5.6),yticks=range(5,-1,-1),yticklabels=['1   Swap','1   Shuffle','1   Difference','2   Swap','2   Shuffle','2   Difference'],xlabel='Millinats per target')
lim=max(abs(k) for ax in axes for k in ax.get_xlim())
for ax in axes:ax.set_xlim(-lim,lim)
f.text(.09,.117,'Blue borrows from the other layer. Green reassigns weights within the same layer. Orange subtracts the shuffle cost from the swap cost.',size=10)
f.text(.09,.057,'Circles and squares show the two feature orientations. Filled markers pass the direction rule. Bars adjust for 144 comparisons.',size=10)
f.savefig('layer-placement.png',dpi=150)
e=read('energy')
f,axes=plt.subplots(1,2,figsize=(12,5.8),facecolor=paper)
f.subplots_adjust(left=.1,right=.97,top=.7,bottom=.24,wspace=.3)
f.text(.045,.9,'Matching the size of a change still leaves its direction free',size=19,color=ink,weight='bold')
f.text(.045,.817,'A second training batch tests how well the calibration carries over. Shaded bands span the recorded starts and both orientations.',size=10.8,color=ink)
for j,ax in enumerate(axes):
 ax.spines[['top','right']].set_visible(False);ax.set_facecolor('none')
 ax.axhline(1-j,color='#8497a5',lw=1)
 ax.set(xticks=range(4),xticklabels=['8','32','128','512'],xlabel='Training update')
 ax.set_title(['Energy relative to the original','Cosine with the original response'][j],weight='bold',color=ink,pad=11)
 for tag,c,ls in [('S1',blue,'-'),('S2',blue,'--'),('R1',green,'-'),('R2',green,'--')]:
  rows=[[r for r in e if r['arm']==tag and int(r['step'])==step] for step in [8,32,128,512]]
  if not j:
   low=[min(float(r['held_min']) for r in row) for row in rows]
   high=[max(float(r['held_max']) for r in row) for row in rows]
   ax.fill_between(range(4),low,high,color=c,alpha=.08)
  ax.plot(range(4),[np.mean([float(r[['held_mean','held_cosine'][j]]) for r in row]) for row in rows],color=c,ls=ls,lw=2,marker=['o','s'][int(tag[1])-1],ms=4)
f.legend(handles=[Line2D([],[],ls=l,color=c,lw=2,label=n) for c,l,n in [(blue,'-','Swap into layer 1'),(blue,'--','Swap into layer 2'),(green,'-','Shuffle layer 1'),(green,'--','Shuffle layer 2')]],loc='lower left',bbox_to_anchor=(.065,.07),frameon=False,ncol=4)
f.text(.09,.04,'A cosine near zero means the original and replacement point in nearly perpendicular directions when pooled across positions.',size=10)
f.savefig('layer-response.png',dpi=150)
r=read('restore')
f,axes=setup('What happens if we put the old weights back?','After training with a replacement, positive values mean the model predicts better with the replacement still in place.')
for ax,p in zip(axes,panels):
 ax.axvline(0,color='#8497a5',lw=1)
 for i,k in enumerate(['S1','R1','S2','R2']):
  for a,dy,marker in [('O',.12,'o'),('P',-.12,'s')]:
   row,=[q for q in r if q['axis']==a and q['panel']==p and q['test']==k]
   v,l,h,s=[float(row[j]) for j in ['mnat','low','high','sign']]
   y=3-i+dy;c=blue if i%2==0 else green
   ax.plot([l,h],[y,y],color=c,lw=1.6)
   ax.scatter(v,y,marker=marker,facecolor=c if s else paper,edgecolor=c,s=27,zorder=3)
 ax.axhline(1.5,color='#c8cfd4',lw=1)
 ax.set(ylim=(-.5,3.5),yticks=[3,2,1,0],yticklabels=['1   Swap','1   Shuffle','2   Swap','2   Shuffle'],xlabel='Millinats per target')
lo=min(ax.get_xlim()[0] for ax in axes);hi=max(ax.get_xlim()[1] for ax in axes)
for ax in axes:ax.set_xlim(min(lo,-.35),hi)
f.text(.09,.117,'Blue shows a readout borrowed from the other layer. Green shows a shuffled readout. Circles and squares show the two feature orientations.',size=10)
f.text(.09,.057,'Exploratory test. Filled markers pass the direction rule. Bars adjust for 48 comparisons within this follow-up.',size=10)
f.savefig('layer-restore.png',dpi=150)
