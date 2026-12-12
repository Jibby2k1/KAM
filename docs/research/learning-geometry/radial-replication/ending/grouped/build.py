import numpy as np
p=np.load('../../sequence/tokens.npz')
# Extract one canonical serialization per sibling set. Enumerate four questions for each of 16 assignments.
h=p['held'].reshape(128,4,16,38)
f=p['fit'].reshape(256,4,16,38)[:,0]
x=np.repeat(f[:,:,None,:],4,axis=2)
r=f[:,:,:32].reshape(256,16,4,8)
x[:,:,:,-5:]=r[:,:,:,:5]
y=(r[:,:,:,6]-17)*2-1
assert np.all((x[:,:,:,:32]==x[:,:,:1,:32]))
assert (x[:,:,0,:32]==f[:,:,:32]).all()
assert len(set(map(bytes,x.reshape(-1,38))))==16384
assert np.mean(abs(y.sum(-1))/8+.5)==.6875
assert np.array_equal(h[:,:,:,:32],np.broadcast_to(h[:,:1,:,:32],h[:,:,:,:32].shape))
assert np.array_equal(np.stack([h[:,i,:,-5:] for i in range(4)],2),h[:,0,:,:32].reshape(128,16,4,8)[:,:,:,:5])
assert set(map(bytes,r[:,0,:,:5].reshape(-1,5))).isdisjoint(map(bytes,h[:,0,0,:32].reshape(-1,8)[:,:5]))
print('Verified all training quadruples, question identity, held names and majority ceiling')
np.savez('tokens.npz',x=np.stack([x.reshape(-1,38)]*2),y=y.ravel(),held=p['held'],label=p['label'],fit=x.reshape(-1,38)[:1024],fy=y.ravel()[:1024])
