import torch as t
import numpy as np
from calibration import forward
class Reader(t.nn.Module):
 def __init__(self,m,p):
  super().__init__()
  self.m=m
  self.p=p
 def forward(self,w,a):
  return forward(self.m,self.p,w,a)[1]
def signs(seed,step,device):
 rng=np.random.default_rng([49300,seed,step])
 x=np.stack([rng.permutation(np.arange(64)) for _ in range(12)])
 return t.tensor(np.where(x<32,-1.,1.).reshape(4,192,1),device=device,dtype=t.float64)
def contrast(x,y,p,target):
 d=y-x
 kl=.5*((y.softmax(-1)-x.softmax(-1))*d).sum(-1)
 mean=(p*d).sum(-1,keepdim=True)
 fish=.5*(p*(d-mean).square()).sum(-1)
 loss=t.logsumexp(y,dim=-1)-t.logsumexp(x,dim=-1)-d.gather(-1,target.unsqueeze(-1)).squeeze(-1)
 return t.stack([kl.mean(),fish.mean(),loss.mean()])
@t.no_grad()
def observe_step(m,probe,dev,patch,seed,step):
 w,a=[v[:16] for v in dev]
 reader=Reader(m,probe)
 params={k:v.detach().double() for k,v in reader.named_parameters()}
 key='m.body.0.qkv.weight'
 base=params[key].clone()
 def logits(k):
  base[192:384].copy_(k)
  params[key]=base
  return t.func.functional_call(reader,params,(w,a))
 pair,dv,dw=[z.double() for z in patch]
 mid=pair.mean(0)
 delta=pair[1]-pair[0]
 p=logits(mid).softmax(-1)
 ds=[delta,*list(delta*signs(seed,step,delta.device)),dv,dw]
 return t.stack([contrast(logits(mid-v/2),logits(mid+v/2),p,w[:,1:]) for v in ds])
