"""Generated distributions only. Check the exact derivative and orthogonality identities."""
import numpy as np
rng=np.random.default_rng(2026)
def softmax(x):
    a=np.exp(x-x.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)
n,d=400,27
p=softmax(rng.normal(size=(n,d)))
s=rng.random((n,d))>.6
s[:,0]=True
s[:,1]=False
c=s*rng.uniform(.01,1.,(n,d))
c/=c.sum(1,keepdims=True)
a=rng.uniform(.01,.9,(n,1))
q=(1-a)*p+a*c
def event(t):
    return np.where(s,(s*t).sum(1)[:,None],((~s)*t).sum(1)[:,None])
r=event(q)/event(p)
m,w=r*p,q/r
A,B=m-p,w-p
def inner(u,v):return (u*v/p).sum(1)
def check(u,v,atol=2e-12):np.testing.assert_allclose(u,v,atol=atol,rtol=1e-12)
check(np.log(q),np.log(m)+np.log(w)-np.log(p))
check(inner(A,B),0)
check(inner(A,q-m),0)
check(inner(q-p,q-p),inner(A,A)+inner(q-m,q-m))
check(B[~s],0)
check(q-p,A+r*B)
check(q-m-w+p,(r-1)*B)
z=rng.standard_normal((n,d))
direction=rng.standard_normal((n,d))
def objective(x):return -.25*((q-m-w+p)*np.log(softmax(x))).sum(1)
h=1.e-4
fd=(objective(z+h*direction)-objective(z-h*direction))/(2*h)
check(fd,(-.25*(r-1)*B*direction).sum(1),1.e-10)
print('400 generated rows pass the log, Fisher, group and gradient checks.')
