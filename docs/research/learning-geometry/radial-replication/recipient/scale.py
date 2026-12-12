import sys,math,time
import torch as t
from torch.nn import functional as F
import numpy as np
from decoder import Decoder,Block,digest
arms=['dot','radial','first','second','identity','raw','matched','across']
def route(g,c,arm,step):
 if arm=='identity':return g.roll(0,-1)
 dim=0 if arm=='across' else -1
 shift=1+(37*step+13)%(g.size(dim)-1)
 if arm=='raw':return g.roll(shift,dim)
 length=c.detach().sqrt().clamp_min(1e-12)
 return (g*length).roll(shift,dim)/length
checks=[0,128,256,512,768,1024]
def score(q,k,arm,step):
 z=q@k.transpose(-1,-2)
 if arm!='dot':
  c=k.square().sum(-1).unsqueeze(-2)
  if c.requires_grad and arm in arms[4:]:c.register_hook(lambda g:route(g,c,arm,step))
  z=z-.5*(c.detach() if arm=='detach' else c)
 if arm=='temp':z=z*math.sqrt(1.5)
 return z/math.sqrt(k.shape[-1])
def attention(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 z=score(q,k,self.arm,self.step)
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
  h.arm='radial' if arm=='radial' or (idx==0 and arm=='first') or (idx==1 and arm=='second') else 'detach'
  if arm=='dot':h.arm='dot'
  if arm in arms[4:]:h.arm=arm if idx==0 else 'radial'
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
 for i in np.roll(np.arange(8),seed%8):
  arm=arms[i];m=make(d,arm,seed,'cuda')
  n=sum(p.numel() for p in m.parameters())
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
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
   z=m(w[:,:-1])[0]
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   grads.append(t.nn.utils.clip_grad_norm_(m.parameters(),1.))
   losses.append(loss.detach());opt.step()
  bag[arm+"moves"]=np.stack(moves)
  bag[arm]=np.stack(heldout);bag[arm+'stats']=np.stack(traces);bag[arm+'time']=np.array(cost)
  bag[arm+'norm']=t.stack(grads).cpu().numpy();bag[arm+'loss']=t.stack(losses).cpu().numpy()
 assert all(t.equal(u,initial['radial']) for a,u in initial.items() if a!="dot")
 assert all(np.isfinite(v).all() for v in bag.values())
 np.savez_compressed(f'pair{cell}_{seed}.npz',**bag)
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
