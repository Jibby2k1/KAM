import numpy as np, torch
from mix import decompose,contrast
torch.set_num_threads(1)
rng=np.random.default_rng(5031)
p=rng.integers(1,9,size=(2,8,150,17)).astype(float);p/=p.sum(-1,keepdims=True)
y=rng.integers(0,17,size=(8,150));rows=[]
for m in p:
 got=decompose(torch.from_numpy(np.log(m)),torch.from_numpy(y))
 r=np.empty((8,150,6))
 for i,j in np.ndindex(8,150):
  a=m[i,j];v=y[i,j];perm=np.argsort(-a,kind='stable')
  k=int(np.where(perm==v)[0][0])+1
  top=a[perm[:k]].sum()
  r[i,j]=[-np.log(a[v]),np.log(k),int(k==1),1/k,np.log(top/(k*a[v])),-np.log(top)]
 np.testing.assert_allclose(r,got.numpy(),atol=1e-12)
 rows.append(got)
u=contrast(*rows).numpy()
d=(rows[1]-rows[0]).numpy()
np.testing.assert_allclose(u[:,1:].sum(-1),d[:,:,0].mean(1),atol=1e-12)
assert (u[:,0]>0).all()
print('Stable sort with ties and exact mass accounting verified across 2,400 outcomes.')
