from learn import *
from concurrent.futures import ProcessPoolExecutor
root=Path('../xpieceprefixtrust-v1/receipts')
sources='wire reviews xsum arxiv c4'.split()
models=['dot','radial']
arms='HDROTEB'
def select(x,g,v,y):
 z=constant(g)
 options=[]
 for l in [1.,.1,.01,.001,0]:
  if l:_,w,grad=fit(x,g,l,z)
  else:w=np.r_[z,np.zeros(x.shape[1])];grad=0
  options.append((gain(w[0]+v@w[1:],y).mean(),w,l,grad))
 return max(options,key=lambda r:r[0])
def run(arg):
 model,seed=arg
 name=f'{model}-{seed}-C.npz'
 with np.load(root/name) as f:data=[f[f'prefix{i}'] for i in range(5)]
 result={}
 for i,d in enumerate(data):
  rest=[v for j,v in enumerate(data) if j!=i]
  tr,va=zip(*(np.split(v,[len(v)*3//4]) for v in rest))
  x,g=get(np.vstack(tr));v,y=get(np.vstack(va));t,h=get(d)
  mu=x.mean(0);sd=x.std(0).clip(.01)
  x,v,t=[((z-mu)/sd).clip(-6,6) for z in (x,v,t)]
  m=x[:,2:].mean(0)
  a=x[:,2:]-m
  lam,V=np.linalg.eigh(a.T@a/len(a)+.01*np.eye(192))
  W=(V/np.sqrt(lam))@V.T
  L=(V*np.sqrt(lam))@V.T
  groups=np.repeat(np.arange(4),list(map(len,tr)))
  means=np.array([a[groups==j].mean(0) for j in range(4)])
  U,S,_=np.linalg.svd((means@W).T,full_matrices=False)
  assert S[2]>1e-6 and S[3]<1e-9
  U=U[:,:3]
  P=W@U@U.T@L
  assert np.max(abs(P@P-P))<1e-9 and np.max(abs(means-means@P))<1e-9
  def drop(z):
   u=z.copy();u[:,2:]-=(z[:,2:]-m)@P
   return u
  xd,vd,td=map(drop,(x,v,t))
  np.testing.assert_allclose(drop(td),td,atol=1e-9)
  sel=[select(j,g,k,y) for j,k in ((x,v),(xd,vd),(x[:,:2],v[:,:2]))]
  w,r,e=[row[1] for row in sel]
  def logit(u,b):return b[0]+u@b[1:]
  H=logit(t,w);D=logit(td,w)
  delta=H-D
  origin=logit(t[:,:2],w[:3])+m@w[3:]
  O=origin+delta
  restore=td.copy();restore[:,2:]+=(t[:,2:]-m)@P
  np.testing.assert_allclose(restore,t,atol=1e-9)
  np.testing.assert_allclose(logit(restore,w),H,atol=1e-9)
  rng=np.random.default_rng([49065,seed,i])
  q=np.linalg.qr(rng.normal(size=(64,192,3)))[0]
  coeff=W@(q@(q.transpose(0,2,1)@(L@w[3:]))[...,None]).squeeze(-1).T
  rand=(t[:,2:]-m)@coeff
  R=gain(H[:,None]-rand,h[:,None]).mean(1)
  scores=np.stack([gain(H,h),gain(D,h),R,gain(O,h),gain(logit(td,r),h),gain(logit(t[:,:2],e),h),gain(d[:,1],h)])
  assert np.isfinite(scores).all()
  slopes=[]
  for j,(u,selv) in enumerate(zip(tr,np.split(v,np.cumsum(list(map(len,va)))[:-1]))):
   z=constant(get(u)[1]);target=get(va[j])[1]
   signal=expit(z+target)-expit(z)
   comp=(selv[:,2:]-m)@P@w[3:]
   rem=(selv[:,2:]-m)@w[3:]-comp
   slopes.append([z,*[(signal*s).mean() for s in [comp,rem]]])
  for key,val in dict(scores=scores,den=d[:,196],delta=delta,remaining=D-origin,random_ms=(rand**2).mean(),slopes=slopes,P=P,w=w,r=r,e=e,settings=[[o[0],o[2],o[3]] for o in sel],H=H).items():result[str(i)+key]=val
 np.savez('fits/'+name,**result)
 return name
if __name__=='__main__':
 os.makedirs('fits',exist_ok=True)
 with ProcessPoolExecutor(max_workers=4) as pool:
  for name in pool.map(run,[(m,s) for s in range(46101,46110) for m in models]):print(name,flush=True)
