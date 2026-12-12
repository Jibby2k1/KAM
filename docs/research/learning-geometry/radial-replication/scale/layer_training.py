import sys,math,time
import torch as t
from torch.nn import functional as F
import numpy as np
from decoder import Decoder,Block,digest
arms=['first','radial','detach','second']
checks=[0,128,256,512,768,1024]
def score(q,k,arm):
 z=q@k.transpose(-1,-2)
 if arm in ('radial','detach'):
  c=k.square().sum(-1).unsqueeze(-2)
  z=z-.5*(c if arm=='radial' else c.detach())
 if arm=='temp':z=z*math.sqrt(1.5)
 return z/math.sqrt(k.shape[-1])
def attention(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=score(q,k,self.arm)
 a=z.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 if self.trace:
  r=k.norm(dim=-1); ent=-(a*a.clamp_min(1e-25).log()).sum(-1)
  self.stats=t.stack([r.mean((0,2)),r.std((0,2)),ent.mean((0,2))],-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(d,arm,seed,dev):
 t.manual_seed(seed);m=Decoder(d=d).to(dev)
 for idx,h in enumerate(m.body[:2]):
  h.forward=attention.__get__(h,Block)
  h.arm='radial' if arm=='radial' or (idx==0 and arm=='first') or (idx==1 and arm=='second') else 'detach'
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
 held=data[16384:]
 def order(seed):return t.tensor(np.random.default_rng(seed).permutation(16384),device='cuda')
 stream=t.cat([first[order(801262)],data[:16384][order(641039)]])
 bag={}
 initial={}
 for i in np.roll(np.arange(4),seed%4):
  arm=arms[i];m=make(d,arm,seed,'cuda')
  n=sum(p.numel() for p in m.parameters())
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  traces=[];cost=[];grads=[];losses=[];heldout=[];elapsed=0.
  for j in range(1025):
   if j in checks:
    t.cuda.synchronize()
    if j:elapsed+=time.perf_counter()-begin
    cost.append(elapsed)
    print(arm,j,digest(m.parameters()),n,flush=True)
    stats,z=diagnose(m,first[:32]);traces.append(stats)
    if not j:initial[arm]=z.cpu()
    if j:heldout.append(evaluate(m,held))
    t.cuda.synchronize();begin=time.perf_counter()
   if j==1024:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
   opt.param_groups[0]['lr']=lr
   w=stream[32*j:32*(j+1)]
   z=m(w[:,:-1])[0]
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   grads.append(t.nn.utils.clip_grad_norm_(m.parameters(),1.))
   losses.append(loss.detach());opt.step()
  bag[arm]=np.stack(heldout);bag[arm+'stats']=np.stack(traces);bag[arm+'time']=np.array(cost)
  bag[arm+'norm']=t.stack(grads).cpu().numpy();bag[arm+'loss']=t.stack(losses).cpu().numpy()
 assert all(t.equal(u,initial['radial']) for u in initial.values())
 assert all(np.isfinite(v).all() for v in bag.values())
 np.savez_compressed(f'pair{cell}_{seed}.npz',**bag)
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
