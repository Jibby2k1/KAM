import numpy as np
z=np.load('aggregate.npz')['z']
rng=np.random.default_rng(53151)
s=rng.multinomial(32,np.ones(32)/32,size=20000)/32
v=rng.multinomial(64,np.ones(64)/64,size=20000)/64
for i in range(2):
 m=z[i,:,:,:, -1].mean((0,3))
 print('accuracy loss strict tie. raw then pooled, distinct paired train')
 print(m.round(6))
 t=z[i,:,:,1,:,:,2].mean(-1)
 print('strict trajectory',t.mean(0).round(5))
 weak=t[:,0,5]<.5
 print('weak',np.flatnonzero(weak)+1900,'recovery at final',t[weak,0,-1],'reached at any checkpoint',t[weak,0,6:].max(1))
 print('reversals below .5',(t[:,:,5]>=.5).__and__(t[:,:,-1]<.5).sum(0))
 d=z[i,:,0,:2,-1,:,2]-z[i,:,1,:2,-1,:,2]
 draw=np.einsum('bs,bf,skf->bk',s,v,d,optimize=True)
 lo=np.quantile(draw,.05/4,axis=0)
 print('raw minus pool distinct and paired',d.mean((0,2)),lo,'pass',np.all(lo>-.02) and (t[weak,0,-1]>=.9).mean()>=.8)
