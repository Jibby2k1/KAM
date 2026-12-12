import numpy as np
f=[np.load(f'replay{i}.npz') for i in range(1200,1232)]
z=np.stack([x['z'] for x in f])
pos=np.array([x['pos'] for x in f])
assert z.shape==(32,4,2,32,6) and np.isfinite(z).all()
np.savez_compressed('aggregate.npz',z=z,pos=pos)
rng=np.random.default_rng(67616)
w,v=[rng.multinomial(32,np.ones(32)/32,size=20000)/32 for i in range(2)]
print('top, balanced, all, perfect, mass, scalar')
print(z.mean((0,3)))
print('negative at init',(~pos).sum(),'negative remains', (z[~pos,:,:,0,5]<0).sum(0))
for d in [z[:,1,0]-z[:,0,0],z[:,1,1]-z[:,0,1],z[:,1,0]-z[:,2,0],z[:,1,1]-z[:,2,1]]:
 draws=np.einsum('bs,bf,sf->b',w,v,d[:,:,3])
 print('perfect gain',d[:,:,3].mean(),np.quantile(draws,[.00625,.99375]))
