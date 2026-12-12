import sys,math,time
import torch as t
from torch.nn import functional as F
import numpy as np
from decoder import Decoder,Block,digest
arms=['dot','radial','dotT','radialT','cosT']
checks=[0,128,256,512,768,1024]
def score(q,k,arm):
 r=math.sqrt(k.shape[-1])
 if arm=='cosT':return (F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2))*r
 z=q@k.transpose(-1,-2)
 if arm.startswith('radial'):z=z-.5*k.square().sum(-1).unsqueeze(-2)
 return z/r
def attention(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=score(q,k,self.arm)
 if hasattr(self,"tau"):z=z*self.tau.exp()[None,:,None,None]
 if hasattr(self,"mode") and self.arm=="radial":z=intervene(self,x,q,k,z)
 a=z.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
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
def pooled(m,x,l,mode):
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
 return m.vocab(m.body(e+m.pos[:x.size(1)]))
@t.no_grad()
def evaluate(m,data,mode):
 x,l=data
 rows=[]
 for w,u in zip(x.split(64),l.split(64)):
  z=pooled(m,w[:,:-1],u[:,mode].long()*2,5)
  n=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten(),reduction='none').view_as(u[:,mode])
  rows.append(t.stack([n,(z.argmax(-1)==w[:,1:]).float()],-1).cpu().numpy())
 return np.concatenate(rows)
def main(seed,cell):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 cv=lambda a:t.tensor(a,device='cuda',dtype=t.long)
 def data(name):
  a=cv(np.load(name+'.npy'));u=t.as_tensor(np.load(name+'-controls.npy'),device='cuda').transpose(0,1)
  return a[-len(u):],u
 order=cv(np.random.default_rng(93831).permutation(32768))
 x,l=[t.cat(v)[order] for v in zip(data('newsfit'),data('medfit'))]
 held=[data(name) for name in ('newsheld','medheld','xsum','arxiv')]
 arm=['dot','radial'][cell//2]
 bag={}
 for mode in range(5):
  m=make(192,arm,seed,'cuda')
  base=list(m.parameters())
  opt=t.optim.AdamW([dict(params=base),dict(params=[],weight_decay=0.)],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  losses=[];grads=[]
  for j in range(1025):
   if j in checks:print(arm+str(mode),j,digest(m.parameters()),sum(p.numel() for p in base),flush=True)
   if j==1024:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
   for group in opt.param_groups:group['lr']=lr
   w=x[32*j:32*(j+1)]
   z=pooled(m,w[:,:-1],l[32*j:32*(j+1),mode].long()*2,5)
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   grads.append(t.nn.utils.clip_grad_norm_(m.parameters(),1.))
   losses.append(loss.detach());opt.step()
  bag[str(mode)+'loss']=t.stack(losses).cpu().numpy()
  bag[str(mode)+'norm']=t.stack(grads).cpu().numpy()
  for i,block in enumerate(held):bag[f'{mode}_{i}']=evaluate(m,block,mode)
 assert all(np.isfinite(a).all() for a in bag.values())
 np.savez_compressed(f'pair{cell}_{seed}.npz',**bag)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
