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
@t.no_grad()
def diagnose(m,panel):
 for h in m.body[:2]:h.trace=True
 z=m(panel[:,:-1])[0]
 for h in m.body[:2]:h.trace=False
 return t.stack([h.stats for h in m.body[:2]]).cpu().numpy(),z
def intervene(h,x,q,k,z):
 c=.5*k.square().sum(-1)/math.sqrt(k.shape[-1])
 w=h.ws
 n=w.shape[1]
 i=t.arange(n,device=x.device)
 pair=(i^1).clamp(max=n-1)
 if h.mode=='off':return q@k.transpose(-1,-2)/math.sqrt(k.shape[-1])
 if h.mode=='offset':return z+1.
 if h.mode=='swap':
  active=(w==w[:,pair])[:,None,None,:] & (pair[None,:]<=i[:,None])[None,None,:,:]
  return z+t.where(active,(c-c[:,:,pair]).unsqueeze(-2),0.)
 if h.mode=='base':
  # Exact frozen-state tilt from cost removal. Exclude queries lacking a class.
  d=(q@k.transpose(-1,-2)/math.sqrt(k.shape[-1])).double()
  valid=~h.future[:n,:n]
  def odds(logits):
   return t.stack([logits.masked_fill(~(valid&g[:,None,None,:]),-t.inf).logsumexp(-1) for g in [~w,w]],-1)
  y=odds(z.double());u=odds(d);a=odds(z.double()+c.double().unsqueeze(-2))
  ok=y.isfinite().all(-1)
  shift=(u-y).diff(dim=-1).squeeze(-1)
  err=(a-u).abs().amax(-1)
  h.report=t.stack([t.where(ok,shift,0.).sum((0,2)),ok.sum((0,2)),t.where(ok,err,0.).amax((0,2))])
 return z
@t.no_grad()
def evaluate(m,held):
 white=t.tensor(np.load('category.npy')<2,device=held.device)
 out=[];reports=[]
 for w in held.split(32):
  x=w[:,:-1];y=w[:,1:];b=white[x];g=white[y]
  cat=2*b.long()+g.long()
  def run(modes):
   for h,a in zip(m.body[:2],modes):
    h.mode=a;h.ws=b
   z=m(x)[0]
   lp=z.double().log_softmax(-1)
   full=-lp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
   binary=-t.stack([lp[...,mask].logsumexp(-1) for mask in [~white,white]],-1).gather(-1,g.long().unsqueeze(-1)).squeeze(-1)
   losses=t.stack([full,binary,full-binary],-1)
   return losses
  base=run(['base','base'])
  vals=[base]
  if m.body[0].arm=='radial':
   reports.append(t.stack([h.report for h in m.body[:2]]))
   vals.extend([run(modes) for modes in [('off','off'),('swap','swap'),('off','keep'),('keep','off'),('offset','offset')]])
  loss=t.stack(vals,1)
  out.append(t.stack([(loss*(cat==c)[:,None,:,None]).mean(2) for c in range(4)],2))
  for h in m.body[:2]:del h.mode
 result=t.cat(out).cpu().numpy()
 if reports:
  v=t.stack(reports)
  assert v[:,:,2].max()<1e-4
  return result,t.cat([v[:,:,:2].sum(0),v[:,:,2:].amax(0)],1).cpu().numpy()
 return result,np.zeros((2,3,3))
def train(seed,cell):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 source=['news','med'][cell%2];d=192
 first,data=[t.tensor(np.load(source+n+'.npy'),device='cuda',dtype=t.long) for n in ['fit','held']]
 assert first.shape==(16384,151) and data.shape==(20480,151)
 if cell>=2:
  kind=['fit','held'][cell-2]
  first,data=[t.tensor(np.load(src+kind+'.npy')[:16384],device='cuda',dtype=t.long) for src in ['news','med']]
 held=t.tensor(np.load('code.npy'),device='cuda',dtype=t.long)
 orders=[t.tensor(np.random.default_rng(o).permutation(32768),device='cuda') for o in [93831,102779]]
 bag={}
 initial={}
 for i in np.roll(np.arange(10),seed%10):
  if i%5>=2:continue
  mode=arms[i%5];arm=mode+str(i//5);m=make(d,mode,seed,'cuda')
  stream=t.cat([first,data[:16384]])[orders[i//5]]
  tau=[p for name,p in m.named_parameters() if name.endswith('.tau')]
  base=[p for name,p in m.named_parameters() if not name.endswith('.tau')]
  temps=[]; print('base',arm,digest(base),flush=True)
  n=sum(p.numel() for p in m.parameters())
  opt=t.optim.AdamW([dict(params=base),dict(params=tau,weight_decay=0.)],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  traces=[];cost=[];grads=[];losses=[];heldout=[];elapsed=0.
  for j in range(1025):
   if j in checks:
    t.cuda.synchronize()
    if j:elapsed+=time.perf_counter()-begin
    cost.append(elapsed)
    print(arm,j,digest(m.parameters()),n,flush=True)
    stats,z=diagnose(m,first[:32]);traces.append(stats)
    if not j:initial[arm]=z.cpu()
    temps.append(t.stack(tau).detach().exp().cpu().numpy() if tau else np.ones((2,3)))
    if j==1024:heldout,bag[arm+'geometry']=evaluate(m,held)
    t.cuda.synchronize();begin=time.perf_counter()
   if j==1024:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
   for group in opt.param_groups:group['lr']=lr
   w=stream[32*j:32*(j+1)]
   z=m(w[:,:-1])[0]
   loss=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten())
   opt.zero_grad(set_to_none=True);loss.backward()
   grads.append(t.nn.utils.clip_grad_norm_(m.parameters(),1.))
   losses.append(loss.detach());opt.step()
  bag[arm+"temp"]=np.stack(temps)
  bag[arm]=np.stack(heldout);bag[arm+'stats']=np.stack(traces);bag[arm+'time']=np.array(cost)
  bag[arm+'norm']=t.stack(grads).cpu().numpy();bag[arm+'loss']=t.stack(losses).cpu().numpy()
 for a in ['radial','dot']:
  assert t.equal(initial[a+'0'],initial[a+'1'])
 assert all(np.isfinite(v).all() for v in bag.values())
 np.savez_compressed(f'pair{cell}_{seed}.npz',**bag)
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
