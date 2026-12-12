import fresh as m
import numpy as np
rng=np.random.default_rng(775431)
import itertools as it
for n,k,used in [(2,96,m.roots),(3,1536,m.tails.ravel())]:
 words=rng.permutation([''.join(x) for x in it.product(m.abc,repeat=n)])
 assert set(used).isdisjoint(words[:k])
 assert len(set(used))==k
assert set(m.roots[:64]).isdisjoint(m.roots[64:])
assert set(m.tails[:64].flat).isdisjoint(m.tails[64:].flat)
print('All 96 stems and 1536 suffixes disjoint from the replication and partitioned without overlap.')
