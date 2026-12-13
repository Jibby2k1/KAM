"""Post hoc common step bound. No confirmatory use."""
import csv,numpy as np
from fractions import Fraction as F
a=F(1,40)
rows=[]
for r in csv.DictReader(open('scores.csv')):
 v=np.array([np.load(f"receipts/{r['model']}-{seed}-{r['arm']}.npz")['episode'+str(['wire','reviews','xsum','arxiv','c4'].index(r['source']))] for seed in range(46101,46110)])
 A,B=[sum(map(F,v[:,:,i].ravel()))/v[:,:,i].size for i in (8,10)]
 assert abs(float(A)-float(r['slope']))<1e-12 and abs(float(B)-float(r['second']))<1e-12
 lo=a*A-2*a*a*B
 assert lo>0
 rows.append(dict(model=r['model'],arm=r['arm'],source=r['source'],fraction=float(a),lower=float(lo),upper=float(a*A),cutoff=float(A/(2*B))))
with open('witness.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for k in ['lower','upper','cutoff']:
 print(k,min(r[k] for r in rows),max(r[k] for r in rows))
