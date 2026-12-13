from dispersion import *
rng=np.random.default_rng(48605)
c,n=rng.uniform(.0001,.99,(2,64,150))
x=compute(c,n,np.array([.2,.3,.4]),.4)
assert x.shape==(2,3,16)
a,b=causal(c,n)
for j in (0,1,16,17,49,149):
 y=n.copy();y[:,j:]=.01
 A,B=causal(c,y)
 np.testing.assert_array_equal(a[:,:j+1],A[:,:j+1])
 np.testing.assert_array_equal(b[:,:j+1],B[:,:j+1])
np.testing.assert_allclose(a[:,0],.5)
np.testing.assert_allclose(b[:,0],.5)
own,_,w,_=evaluate(c,n)
for j in (0,1):
 idx=np.arange(32)+j*32
 random=[];mean=[];pooled=[];phased=[]
 for i in idx:
  d=idx[idx!=i]
  def loss(s):return -np.log((1-s)*c[i]+s*n[i])
  random.append(loss(w[d]).mean(0));mean.append(loss(w[d].mean(0)))
  ll=np.log(expert(c[d],n[d])).reshape(31,3,50,11).sum((0,2))
  pooled.append(loss(grid[ll.sum(0).argmax()]))
  phased.append(loss(grid[ll.argmax(1)].repeat(50)))
 for k,v in [(0,random),(1,mean),(4,pooled),(5,phased)]:
  np.testing.assert_allclose(x[j,:,k],np.array(v).reshape(32,3,50).mean((0,2)),atol=1e-12)
print('Exact donors, position controls, resets and causal edits passed')
