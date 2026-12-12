import numpy as np
r=np.load('case.npz');x=r['x']
np.set_printoptions(precision=6,suppress=True)
a=x.mean((1,2))
print('rows train source, arm, test. columns original binary within mass fallback')
print(a.sum(-2))
print('PPL orig, mass, fallback',np.exp(a.sum(-2)[...,[0,3,4]]))
v=x[:,:,:,:,1,:,0]
d=(v[1]-v[0]).mean(1)
print('C4 group contributions full orig',a[:,:,1,:,0])
print('C4 per-group loss',a[:,:,1,:,0]*307200/r['n'][1])
print('C4 gap by class',d.mean(0),'fraction upper',d.mean(0)[:,1]/d.mean(0).sum(-1))
print('min by start',np.min(d[:,:,1]/d.sum(-1),0),'majority',np.all((d.sum(-1)>0)&(d[:,:,1]>d[:,:,0])))
print('dot minus radial contributions mnat',1000*(a[:,0,:,:,0]-a[:,1,:,:,0]))
for k in (3,4):
 z=x[1,:,:,:,1,:,k].sum(-1)
 print('correction',k,'max start and order PPL',np.exp(z.mean(1)).max(0),np.exp(z.mean(0)).max(0),'pass',max(z.mean(1).max(),z.mean(0).max())<np.log(2046))
