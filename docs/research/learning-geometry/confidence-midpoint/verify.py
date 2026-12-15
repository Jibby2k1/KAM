import numpy as np
from scipy.special import log_softmax,logsumexp
rng=np.random.default_rng(82145)
mx=0
for n in (2,17,2046):
 x=rng.normal(size=(256,n));d=rng.uniform(-1,3,size=(256,1));t=rng.uniform(-1,3,size=(256,1))
 a,b=np.clip(d,.25,2),np.clip(t,.25,2)
 mid=(a+b)/2;actual=np.clip((d+t)/2,.25,2)
 f=lambda m:log_softmax(x*m,axis=1)
 p,q=f(a),f(b)
 lp=(p+q)/2
 z=logsumexp(lp,axis=1,keepdims=True)
 assert z.max()<1e-12
 e=f(mid)-lp+z
 correction=(actual-mid)*x-(logsumexp(actual*x,axis=1,keepdims=True)-logsumexp(mid*x,axis=1,keepdims=True))
 mx=max(mx,abs(e).max(),abs(f(actual)-lp+z-correction).max())
 assert mx<1e-11
 print('vocabulary',n,'rows off midpoint',int((abs(actual-mid)>1e-10).sum()))
print('max absolute error',mx)
x=np.array([0.,1.])
for a,b in ((.5,1.5),(-.5,1.5)):
 lp=lambda r:log_softmax(x*np.clip(r,.25,2))
 p,q,m=lp(a),lp(b),lp((a+b)/2)
 print('slopes',a,b,'savings relative to endpoints by outcome',m-(p+q)/2)
 for r in (.50,.73,.95):
  y=np.array([1-r,r])
  print(r,'endpoint NLL',-y@p,-y@q,'actual',-y@m,'gain over best',min(-y@p,-y@q)+y@m)
