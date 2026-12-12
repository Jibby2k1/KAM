from pathlib import Path
import numpy as np
import fresh
assert set(fresh.roots[:64]).isdisjoint(fresh.roots[64:])
assert set(fresh.tails[:64].flat).isdisjoint(fresh.tails[64:].flat)
a=np.load('replication.npz')
for i in range(32):
 f=np.load(f'replay{930+i}.npz')
 np.testing.assert_array_equal(f['z'],a['z'][i])
 u,w,b,r=fresh.init(930+i)
 assert bool(f['pos'])==bool(a['pos'][i])==bool(b@r>0)
assert all((x>0).all() for x in a['z'][:,1,:,:,5])
print('Disjoint names and all 32 matched result records verified. Independent arms all positive.')
