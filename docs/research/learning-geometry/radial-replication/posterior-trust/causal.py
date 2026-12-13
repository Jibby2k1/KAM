import numpy as np
def mix(g,z):
 # log mixture likelihood relative to A, z = log prior odds of C
 return np.logaddexp(0,z+g)-np.logaddexp(0,z)
def record(x):
 a,u,y,cond,width=x.T[:5]
 c=np.zeros_like(u)
 c[1:]=u[1:]-np.cumsum(u[:-1])/np.arange(1,len(u))
 b=a+c
 la=np.logaddexp(0,a)-a*y
 lc=np.logaddexp(0,b)-b*y
 g=la-lc
 z=np.r_[0.,np.cumsum(g[:-1])]
 trust=np.exp(-np.logaddexp(0,-z))
 gain=np.stack([0*g,g,mix(g,0),mix(g,z),mix(g,np.r_[0.,z[:-1]])],1)
 event=la[:,None]-gain
 ll=event+cond[:,None]
 np.testing.assert_allclose(np.exp(-event[:,3]),(1-trust)*np.exp(-la)+trust*np.exp(-lc),rtol=1e-8,atol=1e-12)
 total=gain.sum(0)
 assert abs(total[3]-mix(total[1],0))<1e-8
 assert -1e-9<=max(0,total[1])-total[3]<=np.log(2)+1e-9
 n=len(a);k=int(np.argmax(y)) if y.any() else n
 q=[t.mean() for t in np.array_split(trust,4)]
 around=[trust[j] if k<n and 0<=j<n else np.nan for j in range(k-2,k+4)]
 return np.r_[n,width.sum(),y.sum(),cond.sum(),ll.sum(0),event.sum(0),q,around,k,gain[:k,3].sum(),gain[k:k+1,3].sum(),gain[k+1:,3].sum()]
import torch as t
from context import setup,states,shift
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
 return np.stack([record(doc) for doc in docs])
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
   with np.load('../xpiececausal-v1/'+name) as old:
    prev=old[f'seq{i}'][:,[0,2]]
    for j,k in [(4,2),(9,6)]:
     np.testing.assert_allclose(r[:,j:j+2].reshape(-1,32,2).sum(1),prev[:,:,k],atol=1e-6,rtol=0)
   docs=np.split(x.cpu().numpy(),n.cumsum()[:-1])
   assert all(len(doc)==size for doc,size in zip(docs,n))
   bag[f'dup{i}']=np.array([len(n)-len({doc[:h].tobytes() for doc in docs}) for h in (150,None)])
   bag[f'seq{i}']=r
