import numpy as np
f=[np.load(f'replay{i}.npz') for i in range(930,962)]
z=np.stack([x['z'] for x in f])
pos=np.array([x['pos'] for x in f])
assert z.shape==(32,2,2,32,6) and np.isfinite(z).all()
np.savez_compressed('replication.npz',z=z,pos=pos)
