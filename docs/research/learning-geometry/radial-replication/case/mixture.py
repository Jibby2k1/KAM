import numpy as np
def mixture(original,adaptive,n=150):
 return (np.log(2)-np.logaddexp(-n*original,-n*adaptive))/n
def fixture():
 rng=np.random.default_rng(81)
 p=rng.uniform(.001,.999,(2,100,150))
 p[:,0]=np.array([[1e-12],[.999]])
 weight=np.full((2,100),.5);loss=np.zeros(100)
 for i in range(150):
  z=weight*p[:,:,i]
  evidence=z.sum(0)
  loss-=np.log(evidence)
  weight=z/evidence
 a,b=-np.log(p).mean(2)
 np.testing.assert_allclose(loss/150,mixture(a,b),atol=1e-12)
if __name__=='__main__':
 fixture()
 r=np.load('mixed.npz')
 orig,adaptive,mix=r['x'].transpose(5,0,1,2,3,4)
 print('Original, adaptive, mixture PPL')
 for a in [orig,adaptive,mix]:print(np.exp(a.mean((1,2))).round(5))
 print('Excess vs original', (mix-orig).mean((1,2)))
 c=mix[1,:,:,:,1]
 print('max PubMed to C4 PPL',np.exp(max(c.mean(0).max(),c.mean(1).max())))
 print('max excess per article over better arm',r['maximum'],'bound',np.log(2)/150)
 assert r['maximum']<=np.log(2)/150+1e-12
