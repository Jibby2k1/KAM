from run import *
t.manual_seed(153);t.set_num_threads(1)
z=t.randn(7,20,dtype=t.double,requires_grad=True)
h=t.arange(20)%5;H=F.one_hot(h,5).double();r=t.arange(1,6).double()/15
g=t.autograd.grad(priorloss(z,H,r),z)[0]*7
G=t.stack([t.autograd.grad(priorloss(z,H,e),z)[0]*7 for e in t.eye(5,dtype=t.double)])
t.testing.assert_close(g,(G*r[:,None,None]).sum(0))
np.testing.assert_allclose(geom(z.detach(),h,H,r),[g.square().sum()/7,((G-g).square()*r[:,None,None]).sum()/7])
m=make('dot',7,'cpu')
x=t.randint(0,2046,(3072,4))
a,s=evaluate(m,x)
x[768:,1:]=4
b,v=evaluate(m,x)
assert s==v and not np.array_equal(a,b) and a[:,3].sum()==6912
print('gradient mean, covariance trace and split checks passed')
