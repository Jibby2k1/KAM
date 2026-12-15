import numpy as np
r=np.random.default_rng(7331)
errs=[]
for i in range(128):
 Q,K=r.normal(size=(2,2,7))
 V=np.eye(2)+r.normal(size=(2,2))*.2
 W=r.normal(size=(2,2));b,mu=r.normal(size=(2,2,1))
 x=r.normal(size=(7,11));y=r.normal(size=(7,17))
 g=r.normal(size=(11,17))
 q=Q@x;k=K@y
 a=V@q+b
 if np.min(abs(a))<1e-4:raise ArithmeticError
 z=abs(a)-mu
 out=q+W@z
 dz=k@g.T
 dW=dz@z.T
 dK=out@g@y.T
 dQ=(dz+V.T@((W.T@dz)*np.sign(a)))@x.T
 pred=np.linalg.solve(V.T,dQ@Q.T-K@dK.T+dW@W.T)
 def score(v):return np.sum(g*((q+W@(abs(v@q+b)-mu)).T@k))
 eps=1e-6
 num=np.array([(score(V+eps*e)-score(V-eps*e))/(2*eps) for e in np.eye(4).reshape(4,2,2)]).reshape(2,2)
 errs.append(np.max(abs(num-pred))/max(1,np.max(abs(pred))))
assert max(errs)<1e-7
print('128 independent central differences, max relative sup error',max(errs))
