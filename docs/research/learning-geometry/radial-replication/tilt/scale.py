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
def frequency(x):
 c=np.bincount(x[:,1:].ravel(),minlength=2046)+.5
 return c/c.sum()
def direction(first,data,dev):
 p=frequency(np.concatenate([first,data]));q=frequency(dev)
 ids=np.argsort(-abs(q-p),kind='stable')[:32]
 d=np.zeros_like(p)
 d[ids]=np.log(q[ids]/p[ids])
 assert (d!=0).sum()==32
 return d
def fit(lp,d,y):
 lo,hi=0.,2.
 target=d[y].mean()
 for _ in range(20):
  mid=(lo+hi)/2
  grad=((lp+mid*d).softmax(-1)*d).sum(-1).mean()-target
  if grad>0:hi=mid
  else:lo=mid
 return (lo+hi)/2
def measure(lp,d,y,alpha):
 def get(z):return z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
 raw=get(lp)
 weighted=lp+alpha*d
 norm=weighted.logsumexp(-1)
 tuned=get(weighted)-norm
 fixed=get(lp+d)-(lp+d).logsumexp(-1)
 shift=alpha*d[y]
 expect=(lp.exp()*(alpha*d)).sum(-1)
 kl=norm-expect
 align=shift-expect
 oth=d[y]==0
 a=t.stack([raw,tuned],-1)
 history=F.pad(a[:,:-1].cumsum(1),(0,0,1,0))
 mix=(history.log_softmax(-1)+a).logsumexp(-1)
 u=lp[...,d==0].logsumexp(-1)
 v=(weighted-norm[...,None])[...,d==0].logsumexp(-1)
 cond=t.where(oth,raw-u-tuned+v,0.)
 vals=t.stack([-raw,-fixed,-tuned,-mix,(tuned-raw)*oth,align,kl,shift,expect,oth.double()],-1).mean(1)
 checks=t.stack([cond.abs().max(),(align-kl-(tuned-raw)).abs().max(),(mix.sum(1)-t.logaddexp(raw.sum(1),tuned.sum(1))+math.log(2)).abs().max(),kl.min()])
 return vals,checks
@t.no_grad()
def evaluate(m,dev,panel,d):
 lp=t.cat([m(x[:,:-1])[0] for x in dev.split(32)]).double().log_softmax(-1)
 alpha=fit(lp,d,dev[:,1:])
 base=-lp.gather(-1,dev[:,1:,None]).squeeze(-1).mean(1)
 del lp
 stats=[];tests=[]
 for x in panel.split(32):
  lp=m(x[:,:-1])[0].double().log_softmax(-1)
  a,h=measure(lp,d,x[:,1:],alpha)
  stats.append(a);tests.append(h)
 h=t.stack(tests)
 assert h[:,:3].max()<1e-8 and h[:,3].min()>-1e-10
 return t.cat(stats).cpu().numpy(),base.cpu().numpy(),np.array(alpha),h.cpu().numpy()
def train(seed,cell):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 d=192
 first=t.tensor(np.load('news'+['fit','held'][cell//2]+'.npy')[:16384],device='cuda',dtype=t.long)
 data=t.tensor(np.load('med'+'fit'+'.npy')[:16384],device='cuda',dtype=t.long)
 dev=t.tensor(np.load('dev.npy'),device='cuda',dtype=t.long)
 dvec=t.tensor(direction(first.cpu().numpy(),data.cpu().numpy(),dev.cpu().numpy()),device='cuda')
 held=t.tensor(np.concatenate([np.load(k+'.npy') for k in ['scipy','sympy','pandas']]),device='cuda',dtype=t.long)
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
    if j==1024:
     heldout,bag[arm+'dev'],bag[arm+'alpha'],bag[arm+'checks']=evaluate(m,dev,held,dvec)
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
