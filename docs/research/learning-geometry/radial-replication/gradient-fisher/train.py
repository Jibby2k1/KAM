from tap import tap
import sys,math,time
import torch as t
from torch.nn import functional as F
import numpy as np
from decoder import Decoder,Block,digest
arms=['dot','radial','dotT','radialT','cosT']
checks=[0,128,256,512,768,1024]
def swap(x,y,k,mode):
 nx=x.norm(dim=-1,keepdim=True);ny=y.norm(dim=-1,keepdim=True)
 nk=k.norm(dim=-1,keepdim=True)
 safe=lambda r:t.where(r>0,r,t.ones_like(r))
 u=k/safe(nk)
 if mode=='I':g=y
 elif mode=='R':g=y-2*(y*u).sum(-1,keepdim=True)*u
 elif mode=='D':g=t.where(ny>0,(y/safe(ny))*nx,x)
 elif mode=='M':g=t.where(nx>0,(x/safe(nx))*ny,y)
 else:raise ValueError(mode)
 target=nx if mode=='D' else ny
 err=(g.norm(dim=-1,keepdim=True)-target).abs()
 info=t.stack([nx.mean(),ny.mean(),((x/safe(nx))*(y/safe(ny))).sum(-1).mean(),
               ((x*u).sum(-1,keepdim=True)/safe(nx)).square().mean(),
               ((y*u).sum(-1,keepdim=True)/safe(ny)).square().mean(),
               (nx==0).float().mean(),(ny==0).float().mean(),(nk==0).float().mean(),
               (err/target.clamp_min(1e-12)).amax(),err.amax()])
 return g,info
def score(q,k,arm,stop=False,block=None):
 r=math.sqrt(k.shape[-1])
 if arm=='cosT':return (F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2))*r
 z=q@k.transpose(-1,-2)
 if block is not None and hasattr(block,'swap_mode') and z.requires_grad:
  dot=[];q0=q.detach();k0=k.detach()
  def observe(g):
   dot.append(g.detach())
  def change(y):
   x=dot.pop().transpose(-1,-2)@q0
   g,info=swap(x,y,k0,block.swap_mode)
   block.record=info.detach()
   if hasattr(block,'tap_h'):block.observation=tap(x,y,k0,block.tap_h,block.tap_mass)
   if hasattr(block,'tap_h'):
    from step import project
    block.candidates=t.stack([project(r.detach(),block.tap_h) for r in (x,y,g)])
   return g
  z.register_hook(observe)
  k.register_hook(change)
 if arm.startswith('radial'):
  penalty=.5*k.square().sum(-1).unsqueeze(-2)
  z=z-(penalty.detach() if stop else penalty)
 return z/r
def attention(self,x):
 b,l,d=x.shape
 h=self.norm(x)
 if hasattr(self,'swap_mode') and t.is_grad_enabled():self.tap_h=h.detach()
 q,k,v=self.qkv(h).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=score(q,k,self.arm,getattr(self,'stop',False),self)
 if hasattr(self,"tau"):z=z*self.tau.exp()[None,:,None,None]
 if hasattr(self,"mode") and self.arm=="radial":z=intervene(self,x,q,k,z)
 a=z.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 if hasattr(self,'swap_mode') and t.is_grad_enabled():self.tap_mass=a.detach().double().sum(-2)
 if self.trace:
  r=k.norm(dim=-1); ent=-(a*a.clamp_min(1e-25).log()).sum(-1)
  self.layout=t.stack([r,ent],-1).transpose(1,2)
  self.stats=t.stack([r.mean((0,2)),r.std((0,2)),ent.mean((0,2))],-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(d,arm,seed,dev):
 t.manual_seed(seed);m=Decoder(d=d).to(dev)
 for h in m.body[:2]:
  h.forward=attention.__get__(h,Block);h.arm=arm;h.trace=False
  if arm.endswith("T"):h.tau=t.nn.Parameter(t.zeros(3,device=dev))
 return m
def pooled(m,x,l,mode,flag=None):
 if mode==0:return m(x)[0]
 e=m.embed(x)
 pos=t.arange(x.size(1),device=x.device)
 if mode in (3,4):
  l=(pos+1).clamp_max(mode-1).expand_as(x)
 if mode==5:l=l.clamp_max(2)
 if mode==7:
  idx=(t.arange(e.size(-1),device=x.device)-38*(l-1).clamp_min(0).unsqueeze(-1))%e.size(-1)
  return m.vocab(m.body(e.gather(-1,idx)+m.pos[:x.size(1)]))
 for lag in range(1,5):
  index=pos-lag-((l-1) if mode==2 else 0)
  if mode!=2:index=index.expand_as(x)
  piece=x.gather(1,index.clamp(0,x.size(1)-1))
  e=e+t.roll(m.embed(piece),38*(1 if mode==6 else lag),-1)*(l>lag).unsqueeze(-1)
 e=e/l.clamp_min(1).float().sqrt().unsqueeze(-1)
 if flag is not None:e=e+flag.unsqueeze(-1)*m.flag
 return m.vocab(m.body(e+m.pos[:x.size(1)]))
@t.no_grad()
def evaluate(m,data,mode,flag=None):
 x,l=data
 rows=[]
 for w,u in zip(x.split(64),l.split(64)):
  a=None if flag is None else flag[len(rows)*64:(len(rows)+1)*64]
  z=pooled(m,w[:,:-1],u,mode,a)
  n=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten(),reduction='none').view_as(u)
  rows.append(t.stack([n,(z.argmax(-1)==w[:,1:]).float()],-1).cpu().numpy())
 return np.concatenate(rows)
