from pathlib import Path
import numpy as np
p=np.load('tokens.npz')
f=p['fit']
masks=[]
for i in range(2):
 train=set(map(bytes,p['x'][i]))
 seen=np.array([bytes(r) in train for r in f])
 assert np.all(seen.reshape(-1,16).sum(1)==4)
 masks.append(seen)
print('Training query subset',len(f)//16,'seen',seen.sum(),'new',(~seen).sum())
out=[]
for j in range(18):
 a=np.load(Path('receipts')/f'pair{2*(j//9)}_{1610+j%9}.npz')
 for i,seen in enumerate(masks):
  z=a[str(i)]
  m=z[:,8192:24576]*p['fy']
  z=z[:,:8192].reshape(6,512,16)
  # Independent flip check using the digit positions in serialized held queries.
  bits=(p['held'][:,:32].reshape(512,16,4,8)[:,:,:,6]-17)
  assert np.array_equal(bits,np.broadcast_to(bits[:1],bits.shape))
  y=p['label'].reshape(512,16)
  margins=[]
  for k in range(4):
   x=z[:,k::4]
   labels=y[k::4]
   v=bits[0]
   assert (2*v[:,k]-1==labels).all()
   dif=[]
   for t in np.where(v[:,k]==1)[0]:
    match=(v==v[t]).sum(1)==3
    u,=np.where(match&(v[:,k]==0))[0]
    dif.append(x[:,:,t]-x[:,:,u])
   margins.append(np.stack(dif,-1))
  d=np.stack(margins,2)
  out.append(np.stack([(m[:,seen]>0).mean(1),(m[:,~seen]>0).mean(1),(m>0).reshape(6,-1,16).all(-1).mean(1),(d>0).mean((1,2,3)),(d>0).all(-1).mean((1,2))],-1))
r=np.array(out).reshape(2,9,2,6,5)
np.testing.assert_allclose(r[...,3:],np.load('aggregate.npz')['held'][...,3:].mean(-2))
print('seen, unseen, all assignments perfect on fit, held flip direction, held uniform direction')
print(r.mean(1)[:,:,-1,:])
