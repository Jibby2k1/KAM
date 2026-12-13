import csv,numpy as np
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
sources=['wire','reviews','xsum','arxiv','c4']
rng=np.random.default_rng(48605)
sample=lambda n:rng.multinomial(n,[1/n]*n,200000)/n
sw=sample(9)
bs={s:sample(32 if j<2 else 48) for j,s in enumerate(sources)}
scores=[];tests=[]
names='random mean own half pooled phased switch rolling dev refit avg_share own_share switch_share rolling_share pooled_share phase_share'.split()
effects='Dispersion Matching MeanBenefit Position OwnBenefit OwnSwitch HalfSwitch RefitSwitch DevSwitch RollSwitch'.split()
for m in ['dot','radial']:
 for arm in 'LF':
  z=[dict(np.load(f'receipts/{m}-{i}-{arm}.npz')) for i in range(46101,46110)]
  for j,s in enumerate(sources):
   v=np.stack([r[f'diag{j}'] for r in z])
   for i,k in enumerate(['early','middle','late','all']):
    tag=dict(model=m,arm=arm,source=s,period=k)
    u=v[:,:,i] if i<3 else v.mean(2)
    scores.append(dict(**tag,**dict(zip(names,u.mean((0,1))))))
    for label,(a,b) in zip(effects,[(0,1),(1,2),(3,1),(4,5),(3,2),(2,6),(3,6),(9,6),(8,6),(7,6)]):
     x=u[:,:,a]-u[:,:,b]
     draws=np.einsum('ij,ij->i',sw,bs[s]@x.T)
     lo,hi=np.quantile(draws,[.025/800,1-.025/800])
     wins=int((x.mean(1)>0).sum())
     tests.append(dict(**tag,test=label,saving=x.mean(),lo=lo,hi=hi,wins=wins,passed=bool(lo>0 and wins>=8)))
assert len(tests)==800
for name in ['tests','scores']:save(name,globals()[name])
for label in effects:
 t=[r for r in tests if r['period']=='all' and r['test']==label]
 print(label,sum(r['passed'] for r in t),sum(r['hi']<0 and r['wins']<=1 for r in t),np.round([1000*r['saving'] for r in t[:5]],2))
for m in ['dot','radial']:
 for a in 'LF':
  print(m,a,sum(r['passed'] for r in tests if r['period']=='all' and r['test'].endswith('Switch') and r['model']==m and r['arm']==a),'of 25')
