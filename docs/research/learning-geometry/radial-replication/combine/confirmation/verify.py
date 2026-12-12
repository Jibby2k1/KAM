import numpy as np
def names(d):
 p=np.load(d+'tokens.npz')
 return np.vstack([p['x'][0],p['held'][:16384]])[:,33:]
x=names('../')
y=names('')
for k in [slice(2),slice(2,5)]:
 a,b=[set(map(tuple,z[:,k])) for z in (x,y)]
 assert a.isdisjoint(b)
 print('disjoint',len(a),len(b))
