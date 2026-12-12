import numpy as np,itertools
rng=np.random.default_rng(932201)
bits=np.array(list(itertools.product(range(2),repeat=4)))
stems=rng.permutation(list(itertools.product(range(16),repeat=2)))[128:]
# Use disjoint blocks of the suffix cube, each with a Latin square of 16 names.
blocks=rng.permutation(list(itertools.product(range(4),repeat=4)))[128:]
letters=np.stack([rng.permutation(16) for _ in range(3)])
sets=[]
for stem,(a,b,c,d) in zip(stems,blocks):
 names=[]
 for x,y in itertools.product(range(4),repeat=2):
  t=letters[np.arange(3),[4*a+x,4*b+y,4*c+(x^y^d)]]
  names.append([*stem,*t])
 names=np.array(names)
 x,y=np.arange(16)//4,np.arange(16)%4
 easy=y^np.array([0,2,3,1])[x]
 hard=2*(x//2)+y//2
 # Independent row/column renaming preserves the construction.
 rows=[]
 for keys in [easy,hard]:
  q=np.stack([rng.permutation(names[keys==j]) for j in rng.permutation(4)])
  rows.append(q)
 sets.append(rows)
a=np.array(sets).transpose(1,0,2,3,4)
assert len(set(map(tuple,a[0,...,2:].reshape(-1,3))))==2048
assert len(set(map(tuple,stems)))==128
for f in range(128):
 assert sorted(map(tuple,a[0,f].reshape(-1,5)))==sorted(map(tuple,a[1,f].reshape(-1,5)))
for j in range(2):
 for k in range(2,5):
  v=a[j,...,k]
  assert np.all((v[...,None]==v[...,None,:]).sum(-1)==1+j)
  for p in [v[:64],v[64:]]:assert len(np.unique(p))==16
 for k,l in itertools.combinations(range(2,5),2):
  assert all(len(set(zip(g[:,k],g[:,l])))==4 for g in a[j].reshape(-1,4,5))
def pack(names):
 n=len(names)
 x=np.full((n,16,4,38),20,dtype=int)
 for k in range(4):
  x[:,:,:,8*k:8*k+5]=names[:,None,None,k,:]
  x[:,:,:,8*k+5]=16
  x[:,:,:,8*k+6]=17+bits[None,:,None,k]
  x[:,:,:,8*k+7]=19
 x[:,:,:,33:]=names[:,None]
 x=x.reshape(-1,38)
 y=np.tile(2*bits.ravel()-1,n)
 r=x[:,:32].reshape(-1,4,8)
 match=(r[:,:,:5]==x[:,None,33:]).all(-1)
 assert np.all(match.sum(1)==1) and np.array_equal(2*(r[:,:,6][match]-17)-1,y)
 return x,y
fit=[pack(j[:64].reshape(-1,4,5)) for j in a]
held=[pack(j[64:].reshape(-1,4,5)) for j in a]
np.savez('tokens.npz',x=np.stack([j[0] for j in fit]),held=np.vstack([j[0] for j in held]),y=fit[0][1])
print('128 families. Disjoint stems and triples, equal name inventories, one or two records per coordinate, unique pairs. Lookup passed.')
