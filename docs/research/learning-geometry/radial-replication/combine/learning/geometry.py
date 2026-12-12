import numpy as np
from pathlib import Path
p=np.load('tokens.npz')
bits=p['y'].reshape(256,16,4)[0]
W=np.stack([np.prod(bits[:,[i for i in range(4) if m>>i&1]],axis=1) for m in range(16)],1)
np.testing.assert_array_equal(W.T@W,16*np.eye(16))
h=p['held'][16384:].reshape(256,16,4,38)[:,0,:,-5:]
match=h[:,:,None,2:]==h[:,None,:,2:]
other=match&~np.eye(4,dtype=bool)[None,:,:,None]
assert (other.sum(2)==1).all() and np.all(other.sum(-1)<=1)
idx=np.concatenate([np.broadcast_to(np.arange(4)[None,:,None],(256,4,1)),other.argmax(2)],-1)
assert (np.sort(idx,-1)==np.arange(4)).all()
def measure(logits):
 x=logits.reshape(len(logits),256,16,4).transpose(0,1,3,2).astype(float)
 coef=x@W/16
 np.testing.assert_allclose(coef@W.T,x,atol=1e-10)
 e=(coef**2).sum(-1)
 np.testing.assert_allclose(e,(x*x).mean(-1),atol=1e-10)
 linear=np.take_along_axis(coef[...,[1,2,4,8]],idx[None],axis=-1)
 target=linear[...,0]
 var=e-coef[...,0]**2
 assert (var>0).all()
 share=linear**2/var[...,None]
 higher=1-share.sum(-1)
 assert higher.min()>-1e-9
 y=bits.T
 full=(x*y>0).all(-1)
 additive=(coef[...,0,None]+coef[...,[1,2,4,8]]@bits.T)
 simple=(additive*y>0).all(-1)
 sufficient=(2*target>np.abs(coef).sum(-1)+1e-9)
 assert not np.any(sufficient&~full)
 return np.concatenate([share,np.stack([higher,target,sufficient,simple,full],-1)],-1).mean((1,2))
def compute(folder,n):
 out=[]
 for c in (0,2):
  for seed in range(1900,1932):
   with np.load(Path(folder)/'receipts'/f'pair{c}_{seed}.npz') as f:
    for k in '13':out.append(measure(f[k][:,16384:32768]))
 z=np.stack(out).reshape(2,32,2,n,9)
 return z
if __name__=='__main__':
 z=compute('.',10)
 np.testing.assert_allclose(z[...,8],np.load('aggregate.npz')['z'][:,:,:,1,:,:,2].mean(-1))
 np.save('geometry.npy',z)
 print('target, letters 3-5, interactions, target coefficient, sufficient, additive, full')
 print(z.mean(1)[:,:,[3,4,5,9]].round(4))
