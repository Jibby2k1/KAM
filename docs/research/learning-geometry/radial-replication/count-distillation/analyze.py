import csv,numpy as np
from pathlib import Path
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
rng=np.random.default_rng(48612)
sample=lambda n:rng.multinomial(n,[1/n]*n,120000)/n
sw=sample(9)
bs={s:sample(32 if j<2 else 48) for j,s in enumerate(sources)}
scores=[];tests=[];history=[]
for m in ['dot','radial']:
 z={a:[dict(np.load(f'receipts/{m}-{i}-{a}.npz')) for i in range(46101,46110)] for a in 'LTCSH'}
 for a,r in z.items():
  train=np.stack([v['rows'][:,0] for v in r]).reshape(9,32,64)
  for i,v in enumerate(train.mean((0,2))):history.append(dict(model=m,arm=a,end=64*(i+1),hard_train_nll=v))
 for j,s in enumerate(sources):
  for step in [1024,2048]:
   tag=dict(model=m,source=s,step=step)
   v={a:np.stack([r[f'eval{step}_{j}'] for r in z[a]])/4800 for a in z}
   for a,x in v.items():
    nll=x[:,:,0].mean()
    scores.append(dict(**tag,arm=a,nll=nll,ppl=np.exp(nll),top1=x[:,:,1].mean()))
   for a,b in [('T','L'),('T','C'),('T','S'),('T','H'),('C','L'),('S','L')]:
    x=v[b][:,:,0]-v[a][:,:,0]
    draws=np.einsum('ij,ij->i',sw,bs[s]@x.T)
    lo,hi=np.quantile(draws,[.025/120,1-.025/120])
    wins=int((x.mean(1)>0).sum())
    tests.append(dict(**tag,arm=a,against=b,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
for name in ['tests','scores','history']:save(name,globals()[name])
for step in (1024,2048):
 for a,b in [('T','L'),('T','C'),('T','S'),('T','H'),('C','L'),('S','L')]:
  t=[r for r in tests if r['step']==step and r['arm']==a and r['against']==b]
  print(step,a,b,sum(r['passed'] for r in t),sum(r['hi']<0 and r['wins']<=1 for r in t),np.round([1000*r['saving'] for r in t],2))
