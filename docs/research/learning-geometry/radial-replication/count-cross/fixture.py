from extra import *
t.set_num_threads(1)
v=t.rand(4800,7,dtype=t.double);v[:,3]*=7.62
v[:,6]=t.arange(4800).double().log1p()
r=t.ones(15,dtype=t.double);r[:2]=t.tensor([.35,.3])
a,b=extra(v,r,r)
assert b[:,0].sum()==len(v)
np.testing.assert_allclose(b.reshape(16,6,6)[:,:,0].sum(0),[1,1,6,24,96,4672])
c,n,q=v[:,:3].T
assert abs(float(b[:,1].sum())-float((2*(n-c)/(n+c)).sum()))<1e-10
for j,(u,w) in enumerate([(q,.35),(c,.3),(c,.35),(q,.3),(q,.5)]):
 t.testing.assert_close(a[:,j],-(u+w*(n-u)).log())
print('Crossed predictions, bin boundaries and derivatives verified')
from run import score
for size in (32,48):
 x=v.repeat(size,1)
 block=score(x,r).reshape(-1,4800,7).mean(1).numpy()
 cross,bins=extra(x,r,r)
 assert block.shape==(size,7) and bins[:,0].sum()==size*4800
 np.testing.assert_allclose(cross.reshape(-1,4800,5).mean(1).numpy()[:,2:4],block[:,[4,6]])
print('Both aggregation shapes passed')
