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
from online import protect
@t.no_grad()
def evaluate(m,held):
 group=t.as_tensor(np.load('group.npy'),device=held.device)
 vals=[]
 for w in held.split(32):
  tokens=w[:,:-1]
  y=w[:,1:]
  z=m(tokens)[0]
  corrected=protect(z,tokens,group)
  lp=z.double().log_softmax(-1)
  def loss(logp):return -logp.gather(-1,y.unsqueeze(-1)).squeeze(-1)
  baseline=loss(lp)
  mix=loss(corrected)
  upper=group[y]
  class_log=t.stack([lp[...,~group].logsumexp(-1),lp[...,group].logsumexp(-1)],-1)
  conditional=baseline+class_log.gather(-1,upper.long().unsqueeze(-1)).squeeze(-1)
  from_first=group[w[:,0]].double()+.5
  to_last=group[w].sum(-1).double()+.5
  def lb(a,n):return a.lgamma()+(n-a).lgamma()-math.lgamma(n)
  binary=lb(from_first,2)-lb(to_last,152)
  alt=conditional.sum(1)+binary
  orig=baseline.sum(1);total=mix.sum(1)
  off=math.log(2)-t.logaddexp(-orig,-alt)
  delta=(off-total).abs()
  gap=total-t.minimum(orig,alt)
  norm=corrected.logsumexp(-1).abs().max(1).values
  assert delta.max()<1e-8 and gap.max()<=math.log(2)+1e-8 and norm.max()<1e-10
  if not vals:
   k=41
   t.testing.assert_close(protect(z[:,:k],tokens[:,:k],group),corrected[:,:k],atol=1e-10,rtol=1e-10)
  vals.append(t.stack([orig/150,total/150,alt/150,conditional.mean(1),delta,gap,norm],1))
 return t.cat(vals).cpu().numpy()
@t.no_grad()
def layout(m,held):
 r=np.load('edits.npz')
 device=held.device
 x=held[2048:3570]
 cat=t.tensor(np.load('category.npy'),device=device)
 def loss(w):
  z=m(w[:,:-1])[0]
  return F.cross_entropy(z.double().flatten(0,1),w[:,1:].flatten(),reduction='none').reshape(len(w),-1)
 vals=[];stats=[]
 for w in held[2048:3584].split(32):
  for h in m.body[:2]:h.trace=True
  vals.append(loss(w))
  for h in m.body[:2]:h.trace=False
  stats.append(t.stack([h.layout for h in m.body[:2]],2))
 orig=t.cat(vals)[:len(x)]
 features=t.cat(stats)[:len(x)]
 groups=cat[x[:,:-1]]
 desc=t.stack([features[groups==c].mean(0) for c in range(5)])
 idx=t.tensor(r['eligible'][:,0],device=device)
 positions=t.tensor(r['eligible'][:,2],device=device)[:,None]+t.arange(12,device=device)-1
 windows=[]
 for a in [x[idx],t.tensor(r['horiz'],device=device,dtype=t.long),t.tensor(r['permuted'],device=device,dtype=t.long)]:
  scores=t.cat([loss(w) for w in t.cat([a,a[:12]]).split(32)])[:len(a)]
  windows.append(scores.gather(1,positions))
 identity=orig[idx].gather(1,positions)
 assert (identity-windows[0]).abs().max()<1e-7
 return orig.cpu().numpy(),t.stack(windows).cpu().numpy(),desc.cpu().numpy()
def train(seed,cell):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 source=['news','med'][cell%2];d=192
 first,data=[t.tensor(np.load(source+n+'.npy'),device='cuda',dtype=t.long) for n in ['fit','held']]
 assert first.shape==(16384,151) and data.shape==(20480,151)
 if cell>=2:
  kind=['fit','held'][cell-2]
  first,data=[t.tensor(np.load(src+kind+'.npy')[:16384],device='cuda',dtype=t.long) for src in ['news','med']]
 held=[t.tensor(np.load(a+'.npy'),device='cuda',dtype=t.long) for a in ['xsum','bills','arxiv','c4']]
 assert all(0<len(x)<=2048 and x.shape[1]==151 for x in held)
 held=[t.cat(held)]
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
    if j==1024:heldout=[evaluate(m,w) for w in held]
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
  bag[arm+'per'],bag[arm+'edit'],bag[arm+'description']=layout(m,held[0])
  bag[arm+"temp"]=np.stack(temps)
  bag[arm]=np.stack(heldout);bag[arm+'stats']=np.stack(traces);bag[arm+'time']=np.array(cost)
  bag[arm+'norm']=t.stack(grads).cpu().numpy();bag[arm+'loss']=t.stack(losses).cpu().numpy()
 for a in ['radial','dot']:
  assert t.equal(initial[a+'0'],initial[a+'1'])
 assert all(np.isfinite(v).all() for v in bag.values())
 np.savez_compressed(f'pair{cell}_{seed}.npz',**bag)
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
