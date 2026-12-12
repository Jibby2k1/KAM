import numpy as np
f=[np.load(f'fit{i}.npz') for i in range(800,832)]
z=np.stack([x['z'] for x in f])
pos=np.array([x['pos'] for x in f])
rng=np.random.default_rng(66351)
w=rng.multinomial(32,np.ones(32)/32,size=20000)/32
v=rng.multinomial(12,np.ones(12)/12,size=20000)/12
print('positive natural',pos.sum(),'fixed',np.load('fixed.npy').mean(0))
for i in range(2):
 a,b=z[:,i,0,-1],z[:,i,1,-1]
 n=np.where(pos[:,None,None],a,b)
 print('top, balanced, all, perfect, mass, scalar')
 print('init',z[:,i,:,0].mean((0,2)))
 print('trained +, -, natural',np.stack([a,b,n]).mean((1,2)))
 print('sign agreement',(a[:,0,5]>0).sum(),(b[:,0,5]<0).sum())
 for d in [a-b,a-n]:
  draws=np.einsum('bs,bf,sf->b',w,v,d[:,:,3])
  print('perfect gain',d[:,:,3].mean(),np.quantile(draws,[.025,.975]))
np.savez_compressed('aggregate.npz',z=z,pos=pos)
