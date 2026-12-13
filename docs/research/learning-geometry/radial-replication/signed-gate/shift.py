"""Exploratory comparison with paired local fits."""
from replay import *
import csv
from infer_gate import MODELS
rows=[]
for i in range(24):
 files=names(i)
 for k in range(4):
  with read(Path('receipts')/files[k+2]) as z,read(Path('receipts')/files[k%2]) as ref:
   for j,step in enumerate(steps):
    d=z[f'score{step}'][:,1]-ref[f'score{step}'][:,1]
    dev=z[f'dev{step}'][2]-ref[f'dev{step}'][2]
    a=np.tanh(z['scales'][j])
    rows.append(dict(seed=49201+i%6,order=i//6,model=MODELS[4+k],step=step,dev=dev,grants=d[:1024].mean(),meetings=(d[1024:1281].mean()+d[1281:].mean())/2,positive=int((a>0).sum()),negative=int((a<0).sum())))
with open('shift.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader()
 w.writerows(rows)
for m in MODELS[4:]:
 for step in steps[1:]:
  a=[r for r in rows if r['step']==step and r['model']==m]
  print(m,step,*[round(1000*np.mean([r[k] for r in a]),2) for k in ('dev','grants','meetings')],sum(r['positive'] for r in a),sum(r['negative'] for r in a))
