from common import *
def ce(D,y,v):
 g=D@v
 return (np.logaddexp(0.,g)-y*g).mean()+.005*(v@v)
def solve(D,y):
 v=np.zeros(D.shape[1])
 for _ in range(25):
  p=sig(D@v)
  g=D.T@(p-y)/len(D)+.01*v
  if abs(g).max()<2e-13:return v
  H=D.T@((p*(1-p))[:,None]*D)/len(D)+.01*np.eye(len(v))
  step=np.linalg.solve(H,g)
  old=ce(D,y,v)
  for k in range(30):
   w=v-step*.5**k
   if ce(D,y,w)<=old+1e-14:
    v=w;break
  else:raise AssertionError('descent')
 raise AssertionError('convergence')
def signed(M,index=0):
 a,s,b=np.linalg.svd(M)
 u=a[...,index]
 d=np.take_along_axis(u,np.argmax(abs(u),axis=-1,keepdims=True),axis=-1)
 assert np.all((s[...,0]-s[...,1])>1e-10)
 assert np.all((s[...,-2]-s[...,-1])>1e-10)
 return np.stack((u,b[...,index,:]),axis=-2)*np.sign(d)[...,None]
def initialize(b,L,P,y,u):
 times=[]
 t=time.perf_counter()
 B=np.stack([solve(L,yy) for yy in y])
 times.append(time.perf_counter()-t)
 t=time.perf_counter()
 e=np.zeros_like(y);R=np.zeros_like(P)
 for h in range(3):
  j=(np.arange(len(L))//256)==h
  v=np.stack([solve(L[~j],yy[~j]) for yy in y])
  e[:,j]=y[:,j]-sig(v@L[j].T)
  assert np.linalg.matrix_rank(L[~j])==15
  R[j]=P[j]-L[j]@np.linalg.lstsq(L[~j],P[~j],rcond=None)[0]
 def moments(a):return (a@R/len(L)).reshape(4,6,6)
 M=moments(e)
 S=signed(M)
 times.append(time.perf_counter()-t)
 t=time.perf_counter()
 pairs=[S,signed(abs(M)),S*np.array([[1],[-1]]),signed(M,-1),np.broadcast_to(np.eye(6)[0],S.shape)]
 sham=[]
 for i in range(3):
  v,perm=randoms(b,i)
  pairs.append(np.broadcast_to(v,S.shape))
  sham.append(signed(moments(e.reshape(4,48,16)[:,perm,:].reshape(4,-1))))
 axes=np.stack(pairs+sham,1)
 assert axes.shape==(4,11,2,6)
 assert abs(np.linalg.norm(axes,axis=-1)-1).max()<1e-12
 theta=np.concatenate([np.broadcast_to(B[:,None],(4,11,15)),axes.reshape(4,11,12)*.5],-1)
 times.append(time.perf_counter()-t)
 t=time.perf_counter()
 ref=np.zeros((4,5,51))
 for i,yy in enumerate(y):
  prod=(L[:,1:7]@S[i,0])*(L[:,7:13]@S[i,1])
  ref[i,0,:15]=B[i]
  for n,a in enumerate([P,prod,P[:,0],u],1):
   D=np.column_stack([L,a])
   ref[i,n,:D.shape[1]]=solve(D,yy)
 times.append(time.perf_counter()-t)
 return theta,ref,S,M,times
def gradient(theta,L,y):
 f,q,k=branches(theta,L)
 l=f+q*k
 error=(sig(l)-y[:,None])/len(L)
 return np.concatenate((error@L,(error*k)@L[:,1:7],(error*q)@L[:,7:13]),-1)+.01*theta
def fit(b):
 L,P,y,p,u=panel(b,1)
 theta,ref,axis,M,times=initialize(b,L,P,y,u)
 states=[theta.copy()]
 m=np.zeros_like(theta);v=m.copy()
 t=time.perf_counter()
 for j in range(1,97):
  g=gradient(theta,L,y)
  if j==1:grad=g.copy()
  m=.9*m+.1*g
  v=.999*v+.001*g*g
  theta-=.03*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1e-8)
  if j in steps:states.append(theta.copy())
 times.append(time.perf_counter()-t)
 out=dict(theta=np.stack(states),ref=ref,grad=grad,axis=axis,mom=M)
 assert all(np.isfinite(v).all() for v in out.values())
 return out,np.array(times)
if __name__=='__main__':
 import platform
 verify('LOCK.sha')
 print(platform.system(),platform.machine(),platform.python_version(),np.__version__)
 timings=[]
 for b in blocks:
  obj,cost=fit(b)
  save(f'fits/{b}.npz',**obj)
  timings.append(cost)
  print(b,round(cost.sum(),3),flush=True)
 print('total seconds linear, signed, other starts, references, matched optimization',np.sum(timings,axis=0))
 seal('TRAINED.sha',['LOCK.sha']+[f'fits/{b}.npz' for b in blocks])
