import numpy as np,json
from pathlib import Path
data=np.load('matched.npz')
m=data['kl'];x=data['changes']
assert np.max(abs(m[...,4]-m[...,5])/m[...,:2].min(-1))<.005
r=json.loads(Path('matched-results.json').read_text())
rng=np.random.default_rng(73139)
for i in range(2):
 ids=rng.integers(12,size=(20000,12))
 for j in range(2):
  change=x[i,j,...,3,:]-x[i,j,...,4,:]
  d=change[...,0]-change[...,1]
  groups=d.reshape(9,12,4,2).mean((0,2,3))
  lower=np.quantile(groups[ids].mean(1),.0125)
  np.testing.assert_allclose(lower,r['low'][i][j])
  np.testing.assert_allclose(d.mean(),r['effect'][i][j])
  assert bool(lower>0 and d.mean((1,2)).min()>0)==r['passed'][i][j]
  print(i,j,d.mean(),lower)
