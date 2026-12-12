import numpy as np
from pathlib import Path
lab=np.load('labels.npz')
g=lab['g']
rows=[]
for k in [0,2]:
 for seed in range(31501,31510):
  with np.load(Path('receipts')/f'pair{k}_{seed}.npz') as v:
   for order in '01':
    for arm in ['dot','radial']:
     logits=v[arm+order][-1].reshape(44,4,2,2,2,2)
     stats=[]
     for h in (0,1):
      score=logits[:,:,:,h,:,:].reshape(44,4,4,2)
      odds=score[...,1]-score[...,0]
      margin=odds*(2*lab['first'][:,None,None]-1)*[1,-1,-1,1]
      stats.append((odds,margin))
     main=np.mean([m.mean((1,2)) for _,m in stats],axis=0)
     sham=abs(stats[1][0]-stats[0][0]).mean((1,2))/2
     complete=np.mean([(m.min(2)>0).mean(1) for _,m in stats],axis=0)
     rows.append(np.stack([main-sham,complete],1))
a=np.array(rows).reshape(2,9,2,2,44,2)
r=np.load('aggregate.npz')
np.testing.assert_allclose(a.mean(4),r['fits'][:,:,:,:,-1,:][...,[2,3]],atol=1e-12)
rng=np.random.default_rng(51832)
w=np.stack([np.bincount(row,minlength=33) for row in rng.choice(33,(20000,33))])[:,g]
draw=rng.choice(9,(20000,9))
for i in [0,1]:
 z=a[:,:,:,i]
 print(i,'group',np.percentile((w@z.mean((0,1,2)))/w.sum(1,keepdims=True),.625,axis=0),'seed',np.percentile(z.mean((0,2,3))[draw].mean(1),.625,axis=0))
