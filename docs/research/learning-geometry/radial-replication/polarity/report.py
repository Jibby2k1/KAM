import numpy as np
a=np.load('replication.npz')
z,pos=a['z'],a['pos']
rng=np.random.default_rng(661)
w,v=[rng.multinomial(32,np.ones(32)/32,size=20000)/32 for i in range(2)]
print('top, balanced, all, perfect, mass, scalar')
print(z.mean((0,3)))
print('negative at init',(~pos).sum(),'negative remains', (z[~pos,:,:,0,5]<0).sum(0))
for d in [z[:,1,0]-z[:,0,0],z[:,1,1]-z[:,0,1],z[:,1,1]-z[:,1,0]]:
 draws=np.einsum('bs,bf,sf->b',w,v,d[:,:,3])
 print('perfect gain',d[:,:,3].mean(),np.quantile(draws,[.05/6,1-.05/6]))
