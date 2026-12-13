from learn import *
from scipy.optimize import check_grad
rng=np.random.default_rng(44)
for n in [1,2,194]:
 x=rng.normal(size=(512,n))
 g=rng.normal(size=512)+x[:,0]
 z=constant(g)
 assert abs((expit(z+g)-expit(z)).mean())<1e-8
 err=check_grad(lambda w:cost(w,x,g,.1)[0],lambda w:cost(w,x,g,.1)[1],rng.normal(size=n+1)/np.sqrt(n))
 assert err<1e-5,err
 v,w,_=fit(x,g,.1,z)
 assert v<-gain(z,g).mean()
 assert w[1]>0
assert abs(constant(np.full(10,10))-12)<1e-6
assert abs(constant(np.full(10,-10))+12)<1e-6
print('Gradient, optimizer and boundary checks passed')
