from stats import *
def check():
 months=[np.load(c+'-month.npy') for c in ('seattlecitycouncil','longbeachcc')]
 grid=np.unique(np.concatenate(months))
 parts=[np.random.default_rng(n).normal(size=(2,9,1,n,3)) for n in (257,276)]
 n=123;g=np.random.default_rng(49183)
 seeds=g.integers(9,size=(n,9))
 times=grid[g.integers(104,size=(n,104))]
 alt=[]
 for s,tm in zip(seeds,times):
  cities=[]
  for x,m in zip(parts,months):
   ix=np.where(m[None,:]==tm[:,None])[1]
   cities.append(x[:,s,0][:,:,ix,1:3].mean((1,2)))
  alt.append(np.mean(cities,axis=0).ravel())
 np.testing.assert_allclose(np.quantile(alt,[.025/4,1-.025/4],axis=0),intervals(parts,months,n),rtol=0,atol=1e-12)
 print('123 explicit paired resamples agree with weighted implementation.')
if __name__=='__main__':check()
