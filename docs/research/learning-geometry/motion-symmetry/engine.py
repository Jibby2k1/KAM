import numpy as np
cuts=np.arange(16,49)
def lse(a,axis=-1):return np.logaddexp.reduce(a,axis)
def blocks(x):
 # Count prior visits and edges from each potential boundary, including start.
 n,t=x.shape[0],x.shape[1]-1
 left=x[:,:-1];right=x[:,1:]
 mask=(left[:,:,None]==left[:,None,:])&np.tri(t,dtype=bool,k=-1)
 def suffix(z):
  return np.cumsum(z[:,:,::-1],axis=-1,dtype=np.int16)[:,:,::-1][:,:,np.r_[0,cuts]]
 visits=suffix(mask);events=suffix(mask&(right[:,:,None]==right[:,None,:]))
 def calc(a):
  val=np.log(events+a)-np.log(visits+16*a)
  val[:, :,1:]*=np.arange(t)[:,None]>=cuts
  return np.pad(val.cumsum(axis=1),((0,0),(1,0),(0,0)))
 l,h=calc(.25),calc(2.)
 def first(a):
  return a[:,np.minimum(np.arange(t+1)[:,None],cuts),0]
 A,B=first(l),first(h)
 no=np.logaddexp(l[:,:,0],h[:,:,0])-np.log(2)
 def both(u,v):return lse(np.logaddexp(A+u[:,:,1:],B+v[:,:,1:]))-np.log(2*len(cuts))
 return np.stack([no,both(l,h),both(h,l)],-1)
def compute(x):return np.concatenate([blocks(x[i:i+128]) for i in range(0,len(x),128)])
def fit(z,arm):
 u=z[:,-1,:];u=np.exp(u-u.max(1,keepdims=True))
 if arm=='carry':u=u[:,:2]
 if arm=='shared':u=np.stack([u[:,0],u[:,1:].mean(1)],1)
 p=np.ones(u.shape[1])/u.shape[1]
 # Concave mixture fit with Euclidean simplex projection and backtracking.
 def project(a):
  v=np.sort(a)[::-1];d=np.arange(1,len(v)+1)
  shift=((v.cumsum()-1)/d)
  return np.maximum(0,a-shift[np.flatnonzero(v>shift)[-1]])
 eta=.1
 for i in range(3000):
  val=u@p;g=(u/val[:,None]).mean(0)
  if g.max()-1<1e-7:break
  q=project(p+eta*g)
  if np.min(u@q)>0 and np.log((u@q)/val).mean()>=.3*g@(q-p):
   p=q;eta=min(eta*1.3,2)
  else:eta*=.5
 else:raise ValueError((p,g))
 if arm=='carry':return np.r_[p,0.]
 if arm=='shared':return np.r_[p[0],p[1]/2,p[1]/2]
 return p
def score(z,p):
 with np.errstate(divide='ignore'):return -np.diff(lse(z+np.log(p)),axis=1)
def paths(seed,n,a=None,mode=None):
 r=np.random.default_rng(seed)
 al=r.choice([.25,2.],n) if a is None else np.full(n,a)
 m=r.choice(3,n,p=[.7,.24,.06]) if mode is None else np.full(n,mode)
 k=r.integers(16,49,n);k[m==0]=65
 def generate(alpha):
  arr=r.gamma(alpha[:,None,None],size=(n,16,16))
  return arr.cumsum(-1)/arr.sum(-1,keepdims=True)
 P=generate(al);Q=generate(np.where(m==2,2.25-al,al))
 x=np.empty((n,65),int);x[:,0]=r.integers(16,size=n)
 for i in range(64):
  ii=np.arange(n),x[:,i]
  row=np.where((i>=k)[:,None],Q[ii],P[ii])
  x[:,i+1]=(r.random((n,1))>row).sum(-1)
 return x,k
if __name__=='__main__':
 ps=[]
 for s in [341,342,343]:
  x,_=paths(s,4096)
  z=compute(x)
  p=[fit(z,k) for k in ['separate','shared','carry']]
  print(s,p,flush=True);ps.append(p)
 np.save('p.npy',ps)
