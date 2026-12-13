from aggregate import *
rng=np.random.default_rng(123)
ix=np.arange(1024)%151
x=rng.normal(size=(8,9,1024))
a,b,c=samples(x,ix,111)
g=np.random.default_rng(49193)
sw=g.integers(9,size=(111,9));cw=g.integers(151,size=(111,151))
y=np.stack([x[:,s][:,:,np.where(t[:,None]==ix)[1]].mean((1,2)) for s,t in zip(sw,cw)])
np.testing.assert_allclose([a,b],np.quantile(y,[.025/8,1-.025/8],axis=0),rtol=0,atol=1e-12)
for i in range(151):np.testing.assert_allclose(c[:,i],x[:,:,ix!=i].mean((1,2)),rtol=0,atol=1e-12)
print('111 uneven cluster resamples, 151 deletions verified')
