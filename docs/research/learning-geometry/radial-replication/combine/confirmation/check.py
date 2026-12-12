import numpy as np
from pathlib import Path
p=np.load('tokens.npz');f=np.load('aggregate.npz')
for i in (0,1):
 for j in range(32):
  with np.load(Path('receipts')/f'pair{2*i}_{1900+j}.npz') as r:
   for a,key in enumerate(('1','3')):
    for l in (0,1):
     x=p['held'][16384*l:16384*(l+1)]
     names=x[:,:32].reshape(-1,4,8)
     match=(names[:,:,:5]==x[:,None,-5:]).all(-1)
     truth=names[:,:,6][match]==18
     v=r[key][-1,16384*l:16384*(l+1)]
     assert (v!=0).all()
     correct=((v>0)==truth).reshape(256,16,4).transpose(0,2,1)
     strict=correct.min(-1)
     loss=(np.logaddexp(0,v)-v*truth).mean()
     a0=f['held'][i,j,a,l,-1].mean(0)
     np.testing.assert_allclose(a0[:3],[correct.mean(),loss,strict.mean()],atol=1e-6)
     if l:
      last=x.reshape(256,16,4,38)[:,0,:,-1]
      order=np.argsort(last,axis=1)
      sorted_hits=np.take_along_axis(strict,order,axis=1).reshape(256,2,2)
      assert sorted_hits.all(-1).mean()==f['pairs'][i,j,a,-1].mean()
print('Independent exact-lookup labels, accuracy, binary loss, query and joint success checked for all 128 fits')
