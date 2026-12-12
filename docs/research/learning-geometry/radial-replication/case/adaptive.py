import numpy as np
r=np.load('case.npz');x=r['x'].sum(-2)
f=np.load('prefix.npz')
binary=f['loss'].mean(1)
base=-np.log([1-f['mass'],f['mass']])
fixed=r['n']@base/307200
np.testing.assert_allclose(x[...,3]-x[...,2],np.broadcast_to(fixed,x[...,2].shape),atol=1e-12)
print('binary fixed and causal',fixed,binary)
for name,z in [('causal',x[...,2]+binary),('causal with extra news frequencies',x[...,4]-fixed+binary)]:
 print(name,'PPL train, arm, test',np.exp(z.mean((1,2))))
 delta=z[1,:,:,:,0]-x[1,:,:,:,0,0]
 c=z[1,:,:,:,1]
 print('PubMed worst extra loss arXiv',max(delta.mean(0).max(),delta.mean(1).max()),'worst C4 PPL',np.exp(max(c.mean(0).max(),c.mean(1).max())))
 print('pubmed->c4 dot wins vs radial',sum((c[:,:,0]-c[:,:,1]).mean(1)<0))
