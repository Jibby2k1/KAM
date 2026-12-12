import numpy as np
r=np.load('layers.npz')
rng=np.random.default_rng(231709)
np.set_printoptions(precision=5)
for i,x in enumerate(r['x']):
 a,b,c,d=x.transpose(1,0,2,3)
 first=(a-b+c-d)/2
 second=(a-c+b-d)/2
 np.testing.assert_allclose(first+second,a-d,atol=1e-13)
 np.testing.assert_allclose(second-first,b-c,atol=1e-13)
 gap=(b-c)[:,-1]
 bl=rng.integers(64,size=(20000,64))
 st=rng.integers(9,size=(20000,9))
 lo=[np.quantile(v[idx].mean(1),.05/4) for v,idx in [(gap.mean(0),bl),(gap.mean(1),st)]]
 wins=(gap.mean(1)>0).sum()
 print(['News','PubMed'][i], 'PPL',np.exp(x[:,:,-1].mean((0,2))))
 print('First, second, difference, interaction in millinats',1000*np.array([first,second,b-c,a-b-c+d]).mean((1,3)))
 print('wins',wins,'lower bounds',lo,'pass',wins>=8 and min(lo)>0)
 print('L2 mean norm, SD, entropy',r['stats'][i,:,:,-1,1].mean((0,2)))
