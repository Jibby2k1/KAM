import numpy as np,torch as t
from context import setup,states,shift
def residuals(u):
 c=np.zeros_like(u)
 c[1:]=u[1:]-np.cumsum(u[:-1])/np.arange(1,len(u))
 return np.stack([np.zeros_like(u),u,c,np.r_[0.,c[:-1]],u-u.mean()],1)
def record(x):
 a,u,y,cond,width,delta,ri,ci,tie=x.T
 p=np.exp(-np.logaddexp(0,-a))
 v=residuals(u)
 odds=a[:,None]+v
 q=np.exp(-np.logaddexp(0,-odds))
 event=np.logaddexp(0,odds)-y[:,None]*odds
 loss=event+cond[:,None]
 err=y-p
 align=err[:,None]*v
 kl=np.logaddexp(0,odds)-np.logaddexp(0,a)[:,None]-p[:,None]*v
 margin=delta[:,None]+v
 correct=np.where((margin>0)|((margin==0)&tie[:,None].astype(bool)),ri[:,None],ci[:,None])
 assert kl.min()>-1e-10 and np.max(kl-v*v/4)<1e-10
 assert np.max(abs(loss[:,0:1]-loss-align+kl))<1e-10
 n=len(y);rep=lambda z:np.full(5,z)
 energy=(v*v).sum(0)
 weighted=((v*v)*(1-1/np.arange(1,n+1))[:,None]).sum(0)
 assert abs(weighted[2]-energy[4])<1e-7
 return np.stack([rep(n),rep(width.sum()),loss.sum(0),correct.sum(0),rep(y.sum()),(loss*y[:,None]).sum(0),event.sum(0),rep(cond.sum()),q.sum(0),((q-y[:,None])**2).sum(0),v.sum(0),align.sum(0),kl.sum(0),v.mean(0)*err.sum(),energy,rep(err.sum()),weighted],1)
def compress(data,heads):
 g,r,h,p,cond,width,delta,ri,ci,tie=data
 a,u=[shift(data,k,head).clamp(-15,15)+b for k,(head,b) in heads.items()]
 return t.stack([g+a,u-a,r,cond,width,delta+a,ri,ci,tie],1)
def panel(m,x,n,info,beta,heads,batch):
 windows=x.unfold(0,151,1)
 starts=np.r_[0,n.cumsum()[:-1]]
 prefix=windows[t.as_tensor(starts,device=x.device)]
 front=t.cat([compress(states(m,w,info,beta),heads) for w in prefix.split(batch)]).reshape(len(n),150,9).cpu().numpy()
 if n.max()>151:
  ix=np.concatenate([np.arange(k+1,k+length-150) for k,length in zip(starts,n)])
  tail=t.cat([compress(states(m,windows[i],info,beta,True),heads) for i in t.as_tensor(ix,device=x.device).split(384)]).cpu().numpy()
  docs=[np.vstack([p,s]) for p,s in zip(front,np.split(tail,(n-151).cumsum()[:-1]))]
 else:docs=front
 assert np.array_equal([len(d) for d in docs],n-1)
 return np.stack([record(doc) for doc in docs]).reshape(-1,32,5,17).sum(1)
@t.no_grad()
def run_causal(m,panels,dev,bag,name):
 device=dev[0].device;beta=float(bag['scale2048']);info=setup(device)
 put=lambda x:t.tensor(x,device=device,dtype=t.long)
 with np.load('../xpiececontext-v1b/'+name) as ref,np.load('views.npz') as d:
  heads={}
  for key in ['biases','weightsA','weightsH']:bag[key]=ref[key]
  for k,i in [('A',2),('H',4)]:
   v=t.tensor(bag['weights'+k],device=device)
   l=(len(v)-1)//3
   heads[k]=((v[:l],v[l:2*l],v[2*l:]),float(bag['biases'][i]))
  for i in range(9):
   if i<5:
    w=panels[i][0];x=w.flatten();n=np.full(len(w),151)
   elif i<8:x,n=put(d[f'x{i-5}0']),d[f'n{i-5}0']
   else:
    x=put(np.load('external.npy'));n=np.full(len(x),151);x=x.flatten()
   r=panel(m,x,n,info,beta,heads,64 if i<5 else 32)
   np.testing.assert_allclose(r[:,:2,:10],ref[f'ctx{i}'][:,[2,4],:10],atol=.0001,rtol=0)
   bag[f'seq{i}']=r
