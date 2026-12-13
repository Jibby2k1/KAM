import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
rng=np.random.default_rng(48607)
sample=lambda n:rng.multinomial(n,[1/n]*n,200000)/n
sw=sample(9)
bs={s:sample(16 if j<2 else 24) for j,s in enumerate(sources)}
scores=[];tests=[]
names='pool own half const phase partial sham dev slope penalty second'.split()
effects='Slope PoolHalf PoolOwn Phase PartialPool PartialOwn PartialSham PartialHalf PartialConst PartialPhase PartialDev'.split()
for m in ['dot','radial']:
 for arm in 'LF':
  z=[dict(np.load(f'receipts/{m}-{i}-{arm}.npz')) for i in range(46101,46110)]
  for j,s in enumerate(sources):
   tag=dict(model=m,arm=arm,source=s)
   v=np.stack([r[f'episode{j}'] for r in z])
   scores.append(dict(**tag,**dict(zip(names,v.mean((0,1))))))
   for k,(a,b) in zip(effects,[(8,None),(2,0),(1,0),(3,4),(0,5),(1,5),(6,5),(2,5),(3,5),(4,5),(7,5)]):
    x=v[:,:,a] if b is None else v[:,:,a]-v[:,:,b]
    draws=np.einsum('ij,ij->i',sw,bs[s]@x.T)
    lo,hi=np.quantile(draws,[.025/220,1-.025/220])
    wins=int((x.mean(1)>0).sum())
    leave=(x.mean(0).sum()-x.mean(0))/(x.shape[1]-1)
    tests.append(dict(**tag,test=k,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8),min_leave=leave.min(),max_leave=leave.max(),max_influence=np.abs(leave-x.mean()).max()))
assert len(tests)==220
for name in ['tests','scores']:save(name,globals()[name])
for label in effects:
 t=[r for r in tests if r['test']==label]
 print(label,sum(r['passed'] for r in t),sum(r['hi']<0 and r['wins']<=1 for r in t),np.round([1000*r['saving'] for r in t[:5]],3))
for m in ['dot','radial']:
 for a in 'LF':
  print(m,a,sum(r['passed'] for r in tests if r['test'].startswith('Partial') and r['model']==m and r['arm']==a),'of 35')
