import numpy as np
r=np.load('summary.npz')
w=r['window'].mean(2)*1000
g=w[:,:,1]-w[:,:,0]
z=(g[:,:,:,:1]-g[:,:,:,1:])[:,:,0]
np.savez_compressed('aggregate.npz',counts=r['counts'],cost=r['cost'],description=r['description'],means=w.mean(-1),docs=z.mean((0,1)))
