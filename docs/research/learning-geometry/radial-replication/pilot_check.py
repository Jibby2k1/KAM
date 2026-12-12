import numpy as np
s=np.load('summary.npz')
a=s['blocks']
print('dot radial projection cost')
print('NLL',a.mean((0,3)))
print('PPL',np.exp(a.mean((0,3))))
d=a[:,:3,2]-a[:,3:4,2]
ix=np.random.default_rng(182741).integers(64,size=(20000,64))
lo=np.quantile(d.mean(0)[:,ix].mean(2),.05/3,axis=1)
np.testing.assert_allclose(lo,s['lower'],atol=1e-12)
ok=(d.mean((0,2))>=.001)&(lo>0)&((d.mean(2)>0).sum(0)>=8)
np.testing.assert_array_equal(ok,s['passed'])
print('lower',lo,'passed',ok)
ed=s['edits']-a[:,2:,2,None,:]
print('gate edits',ed.mean((0,3)),(ed.mean(3)>0).sum(0))
