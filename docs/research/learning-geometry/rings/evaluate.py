from rings import *
def reference(X,y,w):
 X=X[:,:,:3];a=np.column_stack([w[:,:3],np.zeros((S,3))])
 m=v=0;hist=[]
 for j in range(129):
  if j in steps:hist.append(a.copy())
  if j==128:break
  u=mv(X,a[:,:3]);z=np.tanh(mv(X,a[:,3:]))
  e=sigmoid(u*(1+.5*z))-y
  g=np.column_stack([mv(tr(X),e*(1+.5*z)),mv(tr(X),e*u*.5*(1-z*z))])/X.shape[1]
  m=.9*m+.1*g;v=.999*v+.001*g*g
  a-=.05*m/(1-.9**(j+1))/(np.sqrt(v/(1-.999**(j+1)))+1e-8)
 return np.stack(hist)
H=-.25*np.log(.25)-.75*np.log(.75)
def ce(z,p):return np.logaddexp(0,z)-p*z
def meas(z,p,w):
 avg=lambda a:(w*a).sum(-1)
 prob=sigmoid(z)
 loss=avg(ce(z,p));excess=loss-avg(ce(np.log(p/(1-p)),p))
 signed=np.sign(p-.5)*z
 cal=sum(abs(avg((prob-p)*(np.floor(prob*10).clip(0,9)==j))) for j in range(10))
 angular=0
 for sl in [slice(None,z.shape[-1]//2),slice(z.shape[-1]//2,None)]:
  u=w[...,sl];v=z[...,sl]
  angular+=np.sum(u*(v-(u*v).sum(-1,keepdims=True)/u.sum(-1,keepdims=True))**2,-1)
 return np.stack([loss,excess,avg(signed),avg((signed<0)+.5*(signed==0)),avg(abs(prob-p)),cal,angular],-1)
def evaluate(d):
 X,y,w,axis=d['X'],d['y'],d['path'][0,0,0],d['axis']
 ref=reference(X,y,w);metrics=[];refs=[];bounds=[]
 for k,(x,wt) in enumerate(panels_for(axis)):
  p=sigmoid(np.log(9)*x[...,3])
  output=[];benchmark=[];bnd=[]
  for W,A in zip(d['path'],ref):
   z=mv(x,W)
   output.append(meas(z,p,wt))
   a=mv(x[:,:,:3],A[:,:3])
   s=1+.5*np.tanh(mv(x[:,:,:3],A[:,3:]))
   r=meas(a*s,p,wt)
   b=H-.375*(wt*(2*p-1)*a).sum(-1)
   assert (r[:,0]>=b-1e-11).all()
   if k!=3:assert np.max(abs(b-H))<1e-12
   benchmark.append(r);bnd.append(b)
  metrics.append(np.stack(output));refs.append(benchmark);bounds.append(bnd)
 return np.stack(metrics),np.stack(refs),np.stack(bounds)
def check(d,m):
 def costs(n):
  x,wt=list(panels_for(d['axis'],n))[2]
  p=sigmoid(np.log(9)*x[...,3])
  z=mv(x,d['path'][5,:,0])
  return (wt*ce(z,p)).sum(-1)
 c=costs(512)
 np.testing.assert_allclose(costs(256),m[2,5,:,0,:,0])
 e=c-m[2,5,:,0,:,0]
 print('quadrature',e.mean(1))
 assert np.max(abs((e[4]-e[[1,3]]).mean(1)))<.001
def analyze(m):
 r=np.random.default_rng(14102);idx=r.integers(S,size=(12000,S))
 passes=[]
 for j in [5,7]:
  for k,n in enumerate(panels):
   v=m[k,j,:,0,:,0]
   print(n,steps[j],v.mean(1).round(5))
   for i in [3,1]:
    diff=v[i]-v[4];lo,hi=np.quantile(diff[idx].mean(1),[.025/6,1-.025/6])
    print(methods[i],np.round([diff.mean(),lo,hi],5),int((diff>0).sum()))
    if j==5 and k<3:passes.append(lo>.001)
 print('pass',all(passes))
if __name__=='__main__':
 d=dict(np.load('fits.npz'))
 m,r,b=evaluate(d)
 assert np.isfinite(m).all()
 check(d,m)
 np.savez_compressed('eval.npz',metric=m,ref=r,bound=b)
 analyze(m)
