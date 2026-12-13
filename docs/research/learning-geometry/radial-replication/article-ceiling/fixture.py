from ceiling import *
from history import compare
rng=np.random.default_rng(48608)
r=np.array([[0,0],[2,3],[-.5,-.4],[1,-.75]])
m=optimize(r)
np.testing.assert_allclose(m[:,0],[0,1,0,1/6],atol=1e-9)
for a in np.linspace(0,1,1001):assert np.all(np.log1p(a*r).mean(1)<=m[:,2]+1e-12)
for k in [16,24]:
 c,n=rng.uniform(1e-9,.9,(2,k,64,150))
 z,b=measures(c,n)
 old,_=compare(c,n,.3)
 assert z.shape==(4,k,12)
 for j in range(4):
  np.testing.assert_allclose(z[j,:,0],old[:,3+j//2])
  np.testing.assert_allclose(z[j,:,0]-z[j,:,3],z[j,:,7])
  if not j%2:np.testing.assert_allclose(z[j,:,0]+z[j,:,2],old[:,1])
print('Endpoint optima, analytic interior, grid bounds and replay anchors passed.')
