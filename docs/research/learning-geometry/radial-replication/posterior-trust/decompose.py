import numpy as np,csv
from pathlib import Path
h=lambda x:np.logaddexp(x/2,-x/2)-np.log(2)
rng=np.random.default_rng(48263)
x=rng.normal(size=(250,150))
assert np.max(abs((np.logaddexp(0,x.sum(1))-np.log(2))-(np.logaddexp(0,x)-np.log(2)).sum(1)-(h(x.sum(1))-h(x).sum(1))))<1e-10
rows=[]
for i,r in enumerate(csv.DictReader(open('summary.csv'))):
 a=[]
 for seed in range(46101,46110):
  with np.load(f"receipts/{r['model']}-{seed}-C.npz") as f:d=f[f'seq{i%9}']
  A,C,F,P=d[:,4:8].T
  cumulative=h(A-C)
  individual=(A+C)/2-F
  assert individual.min()>-1e-8
  np.testing.assert_allclose(cumulative-individual,F-P,atol=1e-8)
  a.append([v.sum()*1000/(np.log(2)*float(r['bytes'])) for v in (cumulative,individual,F-P)])
 rows.append(dict(model=r['model'],source=r['source'],**dict(zip(['sequence','tokens','net'],np.mean(a,0)))))
with open('coherence.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
