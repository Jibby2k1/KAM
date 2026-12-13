import numpy as np
from pathlib import Path
for model in ('dot','radial'):
 init=set()
 for arm in 'BFT':
  z=np.load(f'{model}-48107-{arm}.npz')
  init.add(str(z['init']))
  assert z['rows'].shape==(128,7)
  np.testing.assert_allclose(z['rows'][:,-1],.1,rtol=1e-5)
  for k in range(2):
   fields={name:x for name,x in zip(z['fields'],z['d128_'+str(k)].transpose(2,0,1))}
   g=np.stack([(fields['plus'+str(i)]+fields['minus'+str(i)])*.5 for i in range(16)])
   e=abs(np.log(g/fields['f']))
   assert np.isfinite(e).all()
   np.testing.assert_allclose(abs(np.log(fields['best']/fields['f'])),e.min(0),atol=1e-10)
   c=fields['coord'];change=fields['remove_radius']
   # Recover original radius via (r+dr)^2 = r^2-c^2
   radius=(-c**2-change**2)/(2*change)
   assert np.min(radius+change)>1e-5
   assert (radius+change>=abs(c)-1e-8).all()
   for sign in ['plus','minus']:
    np.testing.assert_allclose(fields[sign+'_radius'],change,atol=1e-7)
    assert np.max(abs(fields[sign+'_odds']))<1e-7
   print(model,arm,k,'min final radius',round((radius+change).min(),3),'max ratio error',abs(z['rows'][:,-1]/.1-1).max())
 assert len(init)==1
