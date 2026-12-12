import sys,math,time
import torch as t
from torch.nn import functional as F
import numpy as np
from decoder import Decoder,Block,digest
import copy
arms=['radial','sign','size','across','angleSign','angleSize']
samples=[0,127,255,511,767,1023]
def cosine(a,b):
 return F.cosine_similarity(a.double().flatten(),b.double().flatten(),dim=0,eps=1e-30)
def rotate(a,c,step):
 x,y=a[::2],a[1::2]
 perp=t.stack([-y,x],dim=1).reshape_as(a)
 return c*a+((-1)**step)*(1-c.square()).clamp_min(0).sqrt()*perp
def route(g,c,arm,step,log=None):
 length=c.detach().sqrt().clamp_min(1e-12)
 a=g*length
 b=a.roll(1+(37*step+13)%(len(a)-1),0)
 u=t.where(b<0,-a.abs(),a.abs()) if arm in ('sign','angleSign') else t.where(a<0,-b.abs(),b.abs())
 target=u
 if arm.startswith('angle'):
  u=rotate(a,cosine(a,u).clamp(-1,1).to(a.dtype),step)
 if arm=='across':u=b
 if arm=='radial':u=a
 out=g if arm=='radial' else u/length
 if log is not None:
  actual=out*length
  log.append(t.stack([(a==0).sum(),(length<=1e-12).sum(),cosine(a,actual),actual.double().norm()/a.double().norm(),cosine(a,target),((a<0)!=(b<0)).double().mean()]))
 return out
def paired_step(model,opt,w):
 m,o=copy.deepcopy((model,opt))
 m.body[0].arm='plain'
 p=m.body[0].qkv.weight
 pred=m(w[:,:-1])[0]
 loss=F.cross_entropy(pred.flatten(0,1),w[:,1:].flatten())
 o.zero_grad(set_to_none=True);loss.backward()
 grad=p.grad[192:384].clone()
 t.nn.utils.clip_grad_norm_(m.parameters(),1.)
 o.step()
 return grad,p.detach()[192:384].clone()
checks=[0,128,256,512,768,1024]
def score(q,k,arm,step,log=None):
 z=q@k.transpose(-1,-2)
 if arm!='dot':
  c=k.square().sum(-1).unsqueeze(-2)
  if c.requires_grad and arm in arms:c.register_hook(lambda g:route(g,c,arm,step,log))
  z=z-.5*(c.detach() if arm=='detach' else c)
 if arm=='temp':z=z*math.sqrt(1.5)
 return z/math.sqrt(k.shape[-1])
def attention(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=score(q,k,self.arm,self.step,self.log)
 a=z.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 if self.trace:
  self.keys=k.detach()
  r=k.norm(dim=-1); ent=-(a*a.clamp_min(1e-25).log()).sum(-1)
  self.stats=t.stack([r.mean((0,2)),r.std((0,2)),ent.mean((0,2))],-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(d,arm,seed,dev):
 t.manual_seed(seed);m=Decoder(d=d).to(dev)
 for idx,h in enumerate(m.body[:2]):
  h.forward=attention.__get__(h,Block)
  h.arm=arm if idx==0 else 'plain'
  h.log=None
  h.step=0
  h.trace=False
 return m
@t.no_grad()
def diagnose(m,panel):
 for h in m.body[:2]:h.trace=True
 z=m(panel[:,:-1])[0]
 for h in m.body[:2]:h.trace=False
 return t.stack([h.stats for h in m.body[:2]]).cpu().numpy(),z
@t.no_grad()
def evaluate(m,held):
 vals=[]
 for w in held.split(32):
  z=m(w[:,:-1])[0]
  vals.append(F.cross_entropy(z.double().flatten(0,1),w[:,1:].flatten(),reduction='none').reshape(len(w),-1).mean(1))
 return t.cat(vals).cpu().numpy()
def train(seed,cell):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 source=['news','med'][cell%2];d=192
 first,data=[t.tensor(np.load(source+n+'.npy'),device='cuda',dtype=t.long) for n in ['fit','held']]
 assert first.shape==(16384,151) and data.shape==(20480,151)
 held=t.tensor(np.load(source+"fresh.npy"),device="cuda",dtype=t.long)
 assert held.shape==(2048,151)
 def order(seed):return t.tensor(np.random.default_rng(seed).permutation(32768),device='cuda')
 stream=t.cat([first,data[:16384]])[order(123508)]
 bag={}
 initial={}
 for i in np.roll(np.arange(6),seed%6):
  arm=arms[i];m=make(d,arm,seed,'cuda')
  n=sum(p.numel() for p in m.parameters())
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  probes=[];log=[];m.body[0].log=log
  moves=[];traces=[];cost=[];grads=[];losses=[];heldout=[];elapsed=0.
  for j in range(1025):
   if j in checks:
    t.cuda.synchronize()
    if j:elapsed+=time.perf_counter()-begin
    cost.append(elapsed)
    print(arm,j,digest(m.parameters()),n,flush=True)
    stats,z=diagnose(m,first[:32]);traces.append(stats)
    keys=t.stack([h.keys for h in m.body[:2]])
    if not j:base=keys
    moves.append((keys-base).norm(dim=-1).mean((1,3)).cpu().numpy())
    if not j:initial[arm]=z.cpu()
    if j:heldout.append(evaluate(m,held))
    t.cuda.synchronize();begin=time.perf_counter()
   if j==1024:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
   opt.param_groups[0]['lr']=lr
   for h in m.body[:2]:h.step=j
   w=stream[32*j:32*(j+1)]
   if j in samples:
    m.body[0].log=None
    opt.zero_grad(set_to_none=True)
    ref,end=paired_step(m,opt,w)
    m.body[0].log=log
    p=m.body[0].qkv.weight
    before=p.detach()[192:384].clone()
   z=m(w[:,:-1])[0]
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   if j in samples:actual=p.grad[192:384].clone()
   grads.append(t.nn.utils.clip_grad_norm_(m.parameters(),1.))
   losses.append(loss.detach());opt.step()
   if j in samples:
    delta=p.detach()[192:384]-before
    base_step=end-before
    probes.append(t.stack([cosine(actual,ref),actual.norm()/ref.norm(),cosine(delta,base_step),delta.norm()/base_step.norm()]))
  bag[arm+'probe']=t.stack(probes).cpu().numpy()
  bag[arm+'route']=t.stack(log).cpu().numpy()
  bag[arm+"moves"]=np.stack(moves)
  bag[arm]=np.stack(heldout);bag[arm+'stats']=np.stack(traces);bag[arm+'time']=np.array(cost)
  bag[arm+'norm']=t.stack(grads).cpu().numpy();bag[arm+'loss']=t.stack(losses).cpu().numpy()
 assert all(t.equal(u,initial['radial']) for a,u in initial.items() if a!="dot")
 assert all(np.isfinite(v).all() for v in bag.values())
 np.savez_compressed(f'pair{cell}_{seed}.npz',**bag)
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
