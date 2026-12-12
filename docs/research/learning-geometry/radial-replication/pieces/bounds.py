import numpy as np
a=np.load('aggregate.npz')
x=a['sums'][...,0,:,0]/a['counts'][:,0,:]
d=x[:,:,[0,2]]-x[:,:,1:2]
rng=np.random.default_rng(38610)
s=rng.multinomial(9,np.ones(9)/9,size=20000)
b=rng.multinomial(64,np.ones(64)/64,size=20000)
means=np.array([np.average(np.average(d,axis=1,weights=i),axis=-1,weights=j) for i,j in zip(s,b)])
np.testing.assert_allclose(means.mean(0),d.mean((1,4)),atol=.002)
lo=np.quantile(means,.05/16,axis=0)
for line,value in zip([l for l in open('results.log') if ' lo ' in l],lo.reshape(-1,4)):
 np.testing.assert_allclose(np.fromstring(line.split(' lo [')[1].split(']')[0],sep=' '),value,atol=1e-7)
assert (lo>0).all() and (d[:,:,0].mean((1,3))>=.001).all() and (d.mean(-1)>0).all()
print('Independent weighted block means matched all 16 adjusted bounds. Both decoders passed.')
