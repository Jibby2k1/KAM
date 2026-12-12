import os,json,sys,math
from pathlib import Path
import torch as t,numpy as np
import torch.nn.functional as F
from decoder import Decoder,Block,digest
panels=['fineweb','c4','arxiv','pubmed']
def alt(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 if self.arm=='silu':
  r=F.silu(q)
  q=r*(q.norm(dim=-1,keepdim=True)/r.norm(dim=-1,keepdim=True).clamp_min(1e-20))
 z=q@k.transpose(-1,-2)
 if self.arm=='radial':z=z-.5*k.square().sum(-1).unsqueeze(-2)
 a=(z/math.sqrt(d//3)).masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(arm,seed,dev):
 t.manual_seed(seed);m=Decoder().to(dev)
 for h in m.body:
  if isinstance(h,Block) and arm!='dot':
   h.arm=arm;h.forward=alt.__get__(h,Block)
 return m
def first(k):
 v=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 a=np.full(2046,-1)
 for w,i in v.items():
  if i>=2:a[i-2]=ord(w[0])-256
 assert np.array_equal(np.unique(a),np.arange(256))
 return a
def check(dev):
 t.manual_seed(17)
 q,k=t.randn(2,5,32,device=dev,dtype=t.float64)
 z=(q@k.T-.5*k.square().sum(-1))
 t.testing.assert_close(z.softmax(-1),(-.5*(q[:,None]-k).square().sum(-1)).softmax(-1),atol=1e-12,rtol=0)
 for arm in ['dot','radial','silu']:
  m=make(arm,8711,dev)
  a=t.arange(20,device=dev)[None]
  y=m(a)[0];p=y.softmax(-1)
  t.testing.assert_close(y[:,:10],m(a[:,:10])[0],rtol=1e-4,atol=1e-5)
  mask=t.tensor(first('F'),device=dev)
  t.testing.assert_close(t.stack([p[0,0,mask==i].sum() for i in range(256)]).sum(),t.tensor(1.,device=dev))
  assert sum(v.numel() for v in m.parameters())==635742
 print('checks passed',dev,flush=True)
@t.no_grad()
def evaluate(net,k,dev,last):
 results=[]
 head=t.tensor(first(k),device=dev)
 for n in panels:
  f=np.load(k+n+'.npz')
  x=t.tensor(f['x'],device=dev,dtype=t.long)
  u=t.tensor(f['start'],device=dev)
  out=[]
  for i in range(0,len(x),64):
   a=x[i:i+64];s=u[i:i+64]
   r=t.arange(len(a),device=dev)
   inp=a[:,:-1] if last else a[:,:int(s.max())]
   y=net(inp.clamp_min(0))[0]
   p=y[r,s-1].double().softmax(-1)
   mass=(p*(head[None]==head[a[r,s]][:,None])).sum(1)
   if last:
    loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1,reduction='none').reshape(len(a),-1)
    cost=(loss.double()*(t.arange(1,a.size(1),device=dev)>=s[:,None])).sum(1)
   else:cost=t.zeros_like(mass)
   out.append(t.stack([mass,cost],1))
  results.append(t.cat(out).cpu().numpy())
 return np.stack(results)
def run(k,seed):
 dev='cuda';check(dev)
 perm=np.random.default_rng(seed).permutation(16384)
 x=t.tensor(np.load(k+'fit.npz')['x'][perm],device=dev,dtype=t.long)
 out={};logs={}
 for arm in ['dot','radial','silu']:
  m=make(arm,seed,dev)
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  log=logs[arm]=[];losses=[]
  for j in range(513):
   if j in [0,128,512]:
    log.append(digest(m.parameters()))
    out[arm+str(j)]=evaluate(m,k,dev,j==512)
    print(k,seed,arm,j,flush=True)
   if j==512:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   opt.param_groups[0]['lr']=lr
   a=x[j*32:j*32+32]
   y=m(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1)
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step();losses.append(loss.detach())
  out[arm+'loss']=t.stack(losses).cpu().numpy()
 assert len(set(l[0] for l in logs.values()))==1 and all(np.isfinite(v).all() for v in out.values())
 label=k+str(seed)
 np.savez(label+'.npz',**out)
 Path(label+'.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],hashes=logs,gpu=t.cuda.get_device_name(),torch=str(t.__version__)),indent=2))
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 if len(sys.argv)==1:check('cpu')
 else:run(sys.argv[1],int(sys.argv[2]))
