import numpy as np
for p in ['stdlib','numpy']:
 a=np.load(p+'.npz')['means']
 n0=a[2]-a[0];n1=a[3]-a[1]
 m0=a[1]-a[0];m1=a[3]-a[2]
 np.testing.assert_allclose(n1-n0,m1-m0,atol=1e-12)
 np.testing.assert_allclose((n0+n1+m0+m1)/2,a[3]-a[0],atol=1e-12)
 print(p,'paired effects on total at final update, news at med A / B and med at news A / B')
 print([float(v[:,:,-1,:,0].sum(-1).mean()) for v in [n0,n1,m0,m1]])
