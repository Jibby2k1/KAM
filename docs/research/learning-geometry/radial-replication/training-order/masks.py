import torch as t,numpy as np
from base import first
from calibration import forward
def masks(x,flags):
 end,inner=flags[x].unbind(-1)
 pos=t.arange(x.shape[1],device=x.device)
 active=end.clone()
 n=t.zeros_like(x)
 for lag in range(1,5):
  active=active & inner.roll(lag,1) & (pos>=lag)
  n+=active
 return (n>0)&(pos>=2*n)
def logits(m,x,a,tail):
 h=first(m,x,a,None)+a[...,None]*m.flag
 h=m.body[1](h)
 return m.vocab(m.body[2](h[:,-1] if tail else h))
def summary(z,y,offs,rare,nl,width):
 z=z.reshape(-1,2046).double();y=y.flatten()
 r=rare[y];l=nl[y]
 out=[]
 for off in offs:
  u=z+off
  logp=u.log_softmax(-1)
  loss=-logp.gather(1,y[:,None]).flatten()
  binary=-t.where(r,logp[:,rare].logsumexp(1),logp[:,~rare].logsumexp(1))
  out.append(t.stack([t.ones_like(y),width[y],loss,u.argmax(1)==y,r,r*loss,l,l*loss,binary,loss-binary],1))
 return t.stack(out,1)
@t.no_grad()
def view(m,probe,x,n,beta,offs,info,batch=384):
 flags,rare,nl,width=info
 windows=x.unfold(0,151,1)
 starts=np.r_[0,n.cumsum()[:-1]]
 prefix=windows[t.as_tensor(starts,device=x.device)]
 a=masks(prefix[:,:-1],flags)
 head=[]
 for w,b in zip(prefix.split(32),a.split(32)):
  z=logits(m,w[:,:-1],b,False)
  ref=forward(m,probe,w,b)[1]
  t.testing.assert_close(z,ref,rtol=0,atol=0)
  head.append(summary(z*beta,w[:,1:],offs,rare,nl,width).sum(0))
 firsts=t.stack(head)
 ids=np.concatenate([np.arange(k+1,k+length-150) for k,length in zip(starts,n)])
 cut=np.r_[0,(n-151).reshape(-1,32).sum(1).cumsum()]
 assert cut[-1]==len(ids)
 tail=[]
 for ix in t.as_tensor(ids,device=x.device).split(batch):
  if ix.numel()==0:continue
  w=windows[ix]
  z=logits(m,w[:,:-1],masks(w[:,:-1],flags),True)
  tail.append(summary(z*beta,w[:,-1],offs,rare,nl,width))
 suffix=t.cat(tail) if tail else firsts[:0]
 whole=firsts+t.stack([suffix[i:j].sum(0) for i,j in zip(cut,cut[1:])])
 return t.stack([firsts,whole]).cpu().numpy()
@t.no_grad()
def evaluate_transfer(m,probe,dev,bag):
 from offsets import fit
 beta=float(bag['scale2048'])
 off,diag=fit(m,probe,dev,beta)
 np.testing.assert_allclose(diag[0],bag['bias2048'],atol=1e-8,rtol=0)
 bag['offsets']=diag
 device=dev[0].device
 put=lambda x:t.tensor(x,device=device)
 with np.load('views.npz') as d:
  info=(put(d['table']),put(np.load('freq.npy')<10),put(np.load('flags.npy')[:,1]),put(d['width']))
  scores=[]
  for i in range(3):
   pair=[]
   for j in range(2):
    x,n=d[f'x{i}{j}'],d[f'n{i}{j}']
    if i==0 and j==1:
     np.testing.assert_array_equal(x,d['x00']);np.testing.assert_array_equal(n,d['n00'])
    pair.append(view(m,probe,put(x).long(),n,beta,off,info))
   if i==0:np.testing.assert_array_equal(*pair)
   scores.append(pair)
 bag['result']=np.array(scores)
 assert bag['result'].shape==(3,2,2,32,4,10) and np.isfinite(bag['result']).all()
