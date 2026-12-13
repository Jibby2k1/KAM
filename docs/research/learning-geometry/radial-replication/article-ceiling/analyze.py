import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
rng=np.random.default_rng(48608)
sample=lambda n:rng.multinomial(n,[1/n]*n,200000)/n
sw=sample(9)
bs={s:sample(16 if j<2 else 24) for j,s in enumerate(sources)}
scores=[];tests=[]
for m in ['dot','radial']:
 for arm in 'LF':
  z=[dict(np.load(f'receipts/{m}-{i}-{arm}.npz')) for i in range(46101,46110)]
  for j,s in enumerate(sources):
   for idx in range(4):
    tag=dict(model=m,arm=arm,source=s,base=['constant','thirds'][idx//2],direction=['raw','centered'][idx%2])
    v=np.stack([r[f'bound{j}'][idx] for r in z])
    u=np.stack([r[f'common{j}'][idx] for r in z])
    scores.append(dict(**tag,**dict(zip('baseline slope harm saving sham clipped distance loss fraction oracle upper gradient'.split(),v.mean((0,1)))),shared=u[:,1].mean(),shared_upper=u[:,2].mean(),max_gap=max((v[:,:,10]-v[:,:,9]).max(),(u[:,2]-u[:,1]).max())))
    for k,col in zip(['Slope','Harm','Quarter','Sham','Veto'],[1,2,3,4,10]):
     x=v[:,:,col] if k!='Veto' else .005-v[:,:,10]
     draws=np.einsum('ij,ij->i',sw,bs[s]@x.T)
     lo,hi=np.quantile(draws,[.025/400,1-.025/400])
     wins=int((x.mean(1)>0).sum())
     tests.append(dict(**tag,test=k,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
assert len(tests)==400
for name in ['tests','scores']:save(name,globals()[name])
for d in ['raw','centered']:
 for b in ['constant','thirds']:
  print(d,b)
  for label in ['Slope','Harm','Quarter','Sham','Veto']:
   t=[r for r in tests if r['test']==label and r['base']==b and r['direction']==d]
   print(label,sum(r['passed'] for r in t),sum(r['hi']<0 and r['wins']<=1 for r in t),np.round([1000*r['saving'] for r in t[:5]],3))
print('max gap',max(r['max_gap'] for r in scores))
for k in ['shared','oracle','saving','clipped']:
 print(k,min(r[k] for r in scores),max(r[k] for r in scores))
