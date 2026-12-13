import csv,numpy as np
from pathlib import Path
rows=[]
for m in ['dot','radial']:
 for i in range(46101,46110):
  with np.load(f'receipts/{m}-{i}-L.npz') as l:
   base=float(l['offset_norm'])
  for a in 'LHETO':
   with np.load(f'receipts/{m}-{i}-{a}.npz') as z:
    v=float(z['offset_norm'])
    rows.append(dict(model=m,seed=i,arm=a,length=v,reduction=1-v/base))
with open('norms.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for a in 'LHETO':
 x=np.array([r['reduction'] for r in rows if r['arm']==a])
 print(a,len(x),x.min(),x.mean(),x.max())
