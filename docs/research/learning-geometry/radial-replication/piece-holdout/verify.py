from analyze import *
from pathlib import Path
rng=np.random.default_rng(31510)
S=rng.multinomial(9,np.ones(9)/9,size=40000)
W=rng.multinomial(64,np.ones(64)/64,size=40000)
rows=Path('effects.md').read_text().splitlines()[2:]
assert len(rows)==24
for i in range(2):
 for j in range(2):
  d=delta[i,:,j]
  samples=np.concatenate([(np.tensordot(s,d,axes=(1,0))*w[:,:,None]).sum(1)/576 for s,w in zip(np.split(S,40),np.split(W,40))])
  q=np.quantile(samples,[.025/24,1-.025/24],axis=0)
  for k in range(6):
   row=rows.pop(0)
   assert f'[{q[0,k]:+.5f}, {q[1,k]:+.5f}]' in row
   assert f'{d[...,k].mean():+.5f}' in row
   assert f'{(d[...,k].mean(1)>0).sum()}/9' in row
print('Verified 24 means, start counts and intervals from integer multiplicities.')
