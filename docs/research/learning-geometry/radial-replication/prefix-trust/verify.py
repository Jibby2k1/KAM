import numpy as np,csv
from pathlib import Path
from scipy.special import expit
read=lambda n:list(csv.DictReader(open(n+'.csv')))
tests=read('tests');scores=read('scores')
assert len(tests)==20
rng=np.random.default_rng(48953)
def sample(n):return rng.multinomial(n,[1/n]*n,180000)
s=sample(9)
block=[sample(32),sample(16)]
for model in ['dot','radial']:
 for i,source in enumerate(['ACL','Wikipedia']):
  gains=[]
  for seed in range(46101,46110):
   name=f'{model}-{seed}-C.npz'
   with np.load('selected/'+name) as weights,np.load('held/held-'+name) as d:
    x=d[f'prefix{i}'];feat=x[:,:194].copy();feat[:,0]=np.log(1+feat[:,0])
    feat=np.maximum(-6,np.minimum(6,(feat-weights['mean'])/weights['scale']))
    X=np.column_stack([np.ones(len(x)),feat])
    lograt=x[:,195]-x[:,1]
    z={k:X[:,:len(weights[k])]@weights[k] for k in 'KNEHS'}
    z['B']=x[:,1]
    gain={k:np.logaddexp(-np.logaddexp(0,v),lograt-np.logaddexp(0,-v)) for k,v in z.items()}
    gains.append(gain)
  b=x[:,196].reshape(-1,32).sum(1)*np.log(2)/1000
  for k in 'KNEHSB':
   actual=np.array([g[k] for g in gains])
   r,=[r for r in scores if r['model']==model and r['source']==source and r['arm']==k and r['prefix']=='all']
   assert abs(actual.sum()/9/b.sum()-float(r['saving']))<1e-8
   assert abs(float(r['rare_gain'])+float(r['common_gain'])-float(r['saving']))<1e-8
   if k=='H':continue
   a=np.array([g['H']-g[k] for g in gains]).reshape(9,-1,32).sum(2)
   values=((s@a)*block[i]).sum(1)/(9*(block[i]@b))
   lo,hi=np.quantile(values,[.00125,.99875])
   rr,=[r for r in tests if r['model']==model and r['source']==source and r['control']==k]
   np.testing.assert_allclose([float(rr[t]) for t in ['estimate','lo','hi']],[a.sum()/9/b.sum(),lo,hi],atol=1e-8,rtol=0)
   assert int(rr['wins'])==sum(a.sum(1)>0)
   assert int(rr['losses'])==sum(a.sum(1)<0)
print('All twenty intervals, start counts and primary gains verified by sequence likelihoods and an independent bootstrap implementation.')
