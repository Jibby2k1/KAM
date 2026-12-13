"""Exploratory diagnostic after the registered decision. No inferential claims."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
with open('cells.csv') as f:
 rows=list(csv.DictReader(f))
print(rows[0])
keys=('width','arch','start','order','recipient','intervention')
lookup={tuple(r[k] for k in keys):float(r['cal']) for r in rows}
assert len(lookup)==len(rows)==768
out=[];raw=Path('receipts').is_dir()
for i in range(96):
 width=str([192,384][i//48]);arch=['dot','radial'][i%48//24]
 s,o=i%6,i%24//6
 pair=np.array([[lookup[width,arch,str(s),str(o),who,role] for role in ('identity','aligned')] for who in ('CC','CS')])
 a,b=(pair[:,0]-pair[:,1])*1000
 if raw:
  with np.load(Path('receipts')/f'align-{i}.npz') as d:
   assert d['task']==i
   direct=d['score'][:,1:3,:,0]
   np.testing.assert_allclose(direct.mean(-1),pair,atol=1e-12,rtol=0)
   np.testing.assert_allclose((direct[:,0]-direct[:,1]).mean(1)*1000,[a,b],atol=1e-10,rtol=0)
 out.append(dict(width=width,arch=arch,start=s,order=o,cc=a,cs=b,opposite=int(a*b<0),joint=(a+b)/2,asymmetry=(b-a)/2))
with open('reciprocal.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('raw checked',raw,'opposite',sum(r['opposite'] for r in out))
fig,ax=plt.subplots(1,2,figsize=(10,5.7),sharey=True)
fig.subplots_adjust(left=.105,right=.98,bottom=.23,top=.765,wspace=.09)
fig.text(.04,.91,'The same map usually helps one reader and hurts the other',weight='bold',size=16,color='#17364b')
fig.text(.04,.838,'Loss saved by alignment over a direct swap   /   millinats per target   /   each point represents one paired fit',size=10)
lim=max(abs(r[k]) for k in ['cc','cs'] for r in out)*1.09
for a,width in zip(ax,['192','384']):
 a.set_title('Width '+width,loc='left',weight='bold')
 a.set_xlim(-lim,lim);a.set_ylim(-lim,lim)
 a.fill_between([0,lim],0,lim,color='#d4f0d9',alpha=.54)
 a.text(.93*lim,.83*lim,'Both improve',ha='right',color='#206040',size=9)
 a.axhline(0,color='#a5afb6');a.axvline(0,color='#a5afb6')
 a.plot([-lim,lim],[lim,-lim],color='#687c88',lw=1,ls='--')
 for arch,color in [('dot','#007c7d'),('radial','#ca552a')]:
  group=[r for r in out if r['width']==width and r['arch']==arch]
  x,y=np.array([[r['cc'],r['cs']] for r in group]).T
  print(width,arch,'opposite',sum(x*y<0),'correlation',np.corrcoef(x,y)[0,1],'joint',(x+y).mean()/2)
  a.scatter(x,y,color=color,label=arch.title(),alpha=.83,edgecolors='white',linewidths=.4,s=31)
 a.set_xlabel('Clamped reader')
 a.spines[['right','top']].set_visible(False)
ax[0].set_ylabel('Signed-run reader')
ax[0].legend(loc='lower left',frameon=False)
fig.text(.04,.065,'Dashed line = equal gain and loss. Exploratory comparison on 1,024 shared PNNL reports. Fits reuse starts and data orders.',size=9)
fig.savefig('reciprocal.png',dpi=175)
