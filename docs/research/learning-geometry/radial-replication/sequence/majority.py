from pathlib import Path
import numpy as np
p=np.load('tokens.npz')
h=p['held'].reshape(128,4,16,38)
assert (h[:,:,:,0:32]==h[:,:1,:,0:32]).all()
labels=p['label'].reshape(128,4,16)
bits=2*(h[:,:,:,:32].reshape(128,4,16,4,8)[...,6]-17)-1
assert np.array_equal(labels,bits[:,0].transpose(0,2,1))
s=bits.sum(-1)
maj=np.sign(s)
assert np.mean((maj==labels)+.5*(s==0))==.6875
print('held majority baseline',.6875)
# conditional labels at each training value pattern after removing identity
for i,x in enumerate(p['x']):
 raw=x[:,:32].reshape(-1,4,8)[:,:,6]
 val=2*(raw-17)-1
 groups=np.unique(val,axis=0,return_inverse=True)[1]
 y=p['y'];m=np.sign(val.sum(1))
 counts=np.bincount(groups);sums=np.bincount(groups,weights=y)
 print('train',i,'majority',((m==y)+.5*(m==0)).mean(),'best digits only',.5+.5*abs(sums).sum()/len(y))
z=[]
for j in range(18):
 with np.load(Path('receipts')/f'pair{2*(j//9)}_{1610+j%9}.npz') as a:
  l=a['1'][:,:8192].reshape(6,128,4,16)
  sign=np.sign(l)
  loss=np.logaddexp(0,-l*labels)
  mixed=(sign.min(2)!=sign.max(2))
  right=(labels==sign)
  z.append(np.stack([(sign[:,s!=0]==maj[s!=0]).mean(1),right[:,s==0].mean(1),right[:,s!=0].mean(1),mixed.mean((1,2)),loss[:,s==0].mean(1),loss[:,s!=0].mean(1),right.all(2).mean((1,2)),right.all(2)[:,:,abs(s[0,0])!=4].mean((1,2))],1))
print('majority agreement on untied, tied accuracy, untied accuracy, prediction varies by name, tie loss, untied loss, every name right, every name right excluding unanimous patterns')
a=np.array(z).reshape(2,9,6,8)
print(a.mean(1).round(6))
np.save('majority.npy',a)
