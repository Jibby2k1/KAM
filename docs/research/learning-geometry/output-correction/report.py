import numpy as np,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.load(open('results.json'))
def arr(k):return np.array([a[k] for a in d.values()])
m=arr('metrics')
# architecture, seed, time, panel, encoding, slice, temperature, model, measure
v=m.mean((0,1,4))
c=arr('compact').mean((0,1,4))
panels=['FineWeb','C4','arXiv','PubMed']
names=['Ordinary','Fixed','Exposure','Permuted','Refit']
tests=['Native','Matched pairs','Compact']
lines=['# Does a frozen output correction replace training?','','[Design](PLAN.md) · [Proof](Redistribution.lean) · [Axiom audit](Redistribution.audit) · [Aggregates](results.json)','','![Loss by source](output.png)','','## Native prediction','','The first column for each source is the ordinary model. The fixed rule moves 1/41 of the first-byte distribution toward the training histogram. Exposure uses the previous token to set the weight. Permuted uses the same exposure rule after scrambling histogram identities. Refit is the model trained with the extra histogram loss. Average over dot and radial, nine starts and two encodings. Each source uses 2,304 previously examined windows for scoring, separate from the 768 used to set temperature. Each cell gives raw then calibrated loss in nats per token. Lower is better.','','| Source | Updates | Ordinary | Fixed | Exposure | Permuted | Refit |','|---|---:|---:|---:|---:|---:|---:|']
for j,p in enumerate(panels):
 for t,step in enumerate([128,512]):
  lines.append(f'| {p} | {step} | '+' | '.join(f'{a:.5f} / {b:.5f}' for a,b in v[t,j,0,:,:,0].T)+' |')
lines+=['','## What the refit changes relative to exposure','','Calibrated millinats saved per token, except the compact suffix in millibits per byte. Positive favors refitting. Accuracy and mean reciprocal rank changes in percentage points. The format subset is a space followed by ASCII punctuation. The letters subset contains frequent ASCII alphabetic token pieces. They need not be whole words. Matching uses the common distribution of adjacent token pairs across all four sources.','','| Source | Updates | Native | Byte | Within | Matched | Compact | Letters | Format | Accuracy | MRR |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for j,p in enumerate(panels):
 for t,step in enumerate([128,512]):
  z=v[t,j,:,1,2]-v[t,j,:,1,4]
  full,byte,acc,mrr=z[0]
  items=[full,byte,full-byte,z[1,0],c[t,j,1,2,0]-c[t,j,1,4,0],z[3,0],z[4,0],-acc/10,-mrr/10]
  lines.append(f'| {p} | {step} | '+' | '.join(f'{1000*v:+.3f}' for v in items)+' |')
lines+=['','## Primary checks','','Final calibrated loss saved by the refit. Units as above. Intervals resample 576 groups per source, adjusted for 72 comparisons and conditional on the fits, calibrations and empirical matching weights. A check requires positive lower bound and all nine starts positive.','','| Architecture | Source | Slice | vs ordinary | vs fixed | vs exposure |','|---|---|---|---:|---:|---:|']
count=0
for arm,r in d.items():
 for j,test in enumerate(r['tests']):
  for k,label in enumerate(tests):
   cells=[]
   for i in range(3):
    ok=test['passed'][k][i];count+=int(ok)
    a,b,h=1000*np.array([np.mean(test['seeds'],0)[k,i],test['lower'][k][i],test['upper'][k][i]])
    cells.append(f'{a:+.2f} [{b:+.2f}, {h:+.2f}]'+(' ✓' if ok else ''))
   lines.append(f'| {arm} | {panels[j]} | {label} | '+' | '.join(cells)+' |')
lines.append(f'\n{count} of 72 passed. All 72 are required to claim a consistent training gain.')
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print(count,'passed')
fig,axes=plt.subplots(1,2,figsize=(12,5.3))
fig.subplots_adjust(left=.095,right=.965,bottom=.245,top=.74,wspace=.27)
fig.patch.set_facecolor('#f9f8f4')
fig.text(.04,.9,'What does training add to a frozen forecast?',fontsize=20,weight='bold',color='#172843')
fig.text(.04,.829,'Calibrated loss saved at 512 updates    /    18 paired fits    /    Values above zero favor the named method',fontsize=11,color='#36526a')
x=v[1,:,0,1]
z=1000*(x[:,2]-x[:,4])
for ax,title,series,leg in zip(axes,['Against ordinary training','Refit against exposure correction'],[1000*(x[:,0:1,0]-x[:,[1,2,4],0]),np.stack([z[:,1],z[:,0]-z[:,1],z[:,0]],1)],[['Fixed','Exposure','Refit'],['Byte','Within byte','Total']]):
 ax.set_facecolor('#f9f8f4');ax.spines[:].set_visible(False)
 ax.grid(axis='y',alpha=.25);ax.axhline(0,color='#45536b',lw=.9)
 ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=12)
 ax.set_xticks(range(4),panels);ax.tick_params(length=0,pad=6)
 for i,color in enumerate(['#4161a3','#d5823a','#017969']):
  ax.bar(np.arange(4)+.245*(i-1),series[:,i],width=.22,color=color,label=leg[i])
 ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.125),frameon=False)
axes[0].set_ylabel('Millinats per token')
fig.text(.095,.043,'The exposure correction changes the probability of each first byte and preserves the token odds inside each group.',fontsize=10,color='#36526a')
fig.savefig('output.png',dpi=145)
