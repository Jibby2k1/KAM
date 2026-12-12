import numpy as np
p=dict(np.load('grouped/tokens.npz'))
x=p['held']
cases=[]
for k in [2,3,4]:
 z=x.copy()
 i=np.arange(5)
 i[k],i[4]=4,k
 for start in [0,8,16,24,33]:z[:,start:start+5]=x[:,start+i]
 assert np.array_equal(np.sort(z,1),np.sort(x,1))
 r=z[:,:32].reshape(-1,4,8)
 m=(r[:,:,:5]==z[:,None,-5:]).all(-1)
 assert (m.sum(1)==1).all() and np.array_equal(2*(r[:,:,6][m]-17)-1,p['label'])
 assert set(map(bytes,r[:,:,:5].reshape(-1,5))).isdisjoint(map(bytes,p['x'][0,:,:32].reshape(-1,8)[:,:5]))
 cases.append(z)
cases.append(x)
z=x.copy()
for start in [0,8,16,24,33]:z[:,start+2:start+4]=x[:,[start+3,start+2]]
cases[-1]=z
p['fit']=np.vstack([cases[0],cases[1],cases[3]])
np.savez('tokens.npz',**p)
print('Reversal swaps 3–5 and 4–5, sham 3–4. Training names disjoint by stem.')
