from analyze import *
# Recompute from block totals and integer multiplicities, avoiding fractional weights.
assert np.allclose(s*9,np.rint(s*9)) and np.allclose(w*64,np.rint(w*64))
a1=np.rint(s*9);a2=np.rint(w*64)
for h in range(2):
 raw=v[h,...,0].sum(-2)
 for c,b in pairs:
  y=raw[:,b]-raw[:,c]
  counts=n.sum((1,2))
  est=np.array([(a1[i]@y.reshape(9,-1)).reshape(4,64)@a2[i] for i in range(len(a1))])/(counts*9)
  expected=np.einsum('bs,bf,spf->bp',s,w,x[h,:,b,:,:,0]-x[h,:,c,:,:,0],optimize=True)
  np.testing.assert_allclose(est,expected,rtol=1e-10,atol=1e-12)
print('All 1,280,000 resampled contrasts reproduced from integer block multiplicities.')
