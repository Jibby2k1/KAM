import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
pairs=['CL','CU','CG','CP','GU','PG','UL','GL']
rng=np.random.default_rng(48613)
sample=lambda n:rng.multinomial(n,[1/n]*n,240000)/n
sw=sample(9)
bs={s:sample(32 if j<2 else 48) for j,s in enumerate(sources)}
scores=[];tests=[];history=[]
for m in ['dot','radial']:
 z={a:[dict(np.load(f'receipts/{m}-{i}-{a}.npz')) for i in range(46101,46110)] for a in 'LCUGP'}
 for a,r in z.items():
  train=np.stack([v['rows'][:,0] for v in r]).reshape(9,32,64)
  for i,v in enumerate(train.mean((0,2))):history.append(dict(model=m,arm=a,end=64*(i+1),hard_train_nll=v))
 for j,s in enumerate(sources):
  for step in (0,1024,2048):
   for kind in ('eval','cal'):
    tag=dict(model=m,source=s,step=step,kind=kind)
    v={a:np.stack([r[f'{kind}{step}_{j}'] for r in z[a]])/4800 for a in z}
    for a,x in v.items():
     nll=x[:,:,0].mean()
     b=np.array([r[f'scale{step}'] for r in z[a]])
     t=np.array([r[f'stats{step}_{j}'].mean(0) for r in z[a]])
     k=5 if kind=='cal' else 0
     scores.append(dict(**tag,arm=a,nll=nll,ppl=np.exp(nll),top1=x[:,:,1].mean(),temperature_inverse=b.mean() if k else 1.,entropy=t[:,k].mean(),confidence=t[:,6 if k else 2].mean(),peak_loss=t[:,7 if k else 3].mean(),margin=(t[:,4]*(b if k else 1)).mean(),raw_rms=t[:,1].mean()))
    if step==0:continue
    means={a:np.einsum('ij,ij->i',sw,bs[s]@q[:,:,0].T) for a,q in v.items()}
    for a,b in pairs:
     x=v[b][:,:,0]-v[a][:,:,0]
     draws=means[b]-means[a]
     lo,hi=np.quantile(draws,[.025/320,1-.025/320])
     wins=int((x.mean(1)>0).sum())
     tests.append(dict(**tag,arm=a,against=b,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
assert len(tests)==320
for name in ['tests','scores','history']:save(name,globals()[name])
for step in (1024,2048):
 for kind in ('eval','cal'):
  for a,b in pairs:
   t=[r for r in tests if r['step']==step and r['kind']==kind and r['arm']==a and r['against']==b]
   print(step,kind,a+b,sum(r['passed'] for r in t),sum(r['hi']<0 and r['wins']<=1 for r in t),np.round([1000*r['saving'] for r in t],2))
