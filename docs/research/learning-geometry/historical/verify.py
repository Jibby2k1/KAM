import json,numpy as np
from pathlib import Path
out=Path('../../results/xcounttransfer-union-v1')
d=json.loads((out/'aggregate.json').read_bytes())
z=np.load(out/'clusters.npz')
n=z['n']; B,C,M,S=z['sums'].T
assert n.sum()==40640 and len(n)==27
delta=np.stack([B-M,C-M,S-M],axis=1)
w=np.stack([np.bincount(r,minlength=27) for r in np.random.Generator(np.random.PCG64(83021)).integers(27,size=(48000,27))])
ci=np.quantile((w@delta)/(w@n)[:,None],[1/120,119/120],axis=0)
for i,k in enumerate(['BM','CM','SM']):
 row=d['savings'][k]
 np.testing.assert_allclose([row['mean'],*row['adjusted']],[delta[:,i].sum()/n.sum(),*ci[:,i]],rtol=0,atol=1e-12)
assert bool((ci[0]>.001).all())==d['pass']
print('Verified paired family multiplicities, denominator and decision.')
