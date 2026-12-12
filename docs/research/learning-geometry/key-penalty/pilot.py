from decoder import Decoder,Block,digest
import math,sys,json,torch as t,numpy as np
import torch.nn.functional as F
from pathlib import Path
root=Path('../xbyte-neural-v1')
arms=['dot','radial','mid','penalty','temperature']
names=['fineweb','c4','arxiv','pubmed']
def forward(self,x):
 b,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 scale=self.theta.exp()[None,:,None,None] if hasattr(self,'theta') else 1.
 if self.arm=='equivalent':
  root=(.5*scale).sqrt()
  q=q/root;k=k*root
 z=q@k.transpose(-1,-2)
 if self.arm!='dot':
  coef=.5 if self.arm in ['radial','equivalent'] else .25
  if self.arm=='penalty':coef=coef*scale
  z=z-coef*k.square().sum(-1).unsqueeze(-2)
 if self.arm=='temperature':z=z*scale
 z=z/math.sqrt(d//3)
 mask=self.future[:l,:l]
 if self.track:
  with t.no_grad():
   u=z.double().masked_fill(mask,0.)
   mean=u.sum(-1,keepdim=True)/t.arange(1,l+1,device=z.device)
   self.rms=((u-mean).masked_fill(mask,0.).square().sum((0,2,3))/(b*l*(l+1)/2)).sqrt().cpu().numpy()
 a=z.masked_fill(mask,-t.inf).softmax(-1)
 h=x+self.out((a@v).transpose(1,2).reshape(b,l,d))
 return h+self.ff(h)
def make(arm,seed,dev):
 t.manual_seed(seed);m=Decoder().to(dev)
 for h in m.body[:2]:
  h.forward=forward.__get__(h);h.arm=arm;h.track=False
  if arm in arms[-2:]:h.theta=t.nn.Parameter(t.zeros(3,device=dev))
 return m
def check(dev):
 x=t.arange(32,device=dev).reshape(2,16)
 ref=None
 for arm in arms:
  m=make(arm,42,dev).double()
  y=m(x)[0]
  assert sum(p.numel() for p in m.parameters())==635742+6*(arm in arms[-2:])
  t.testing.assert_close(y[:,:8],m(x[:,:8])[0],atol=1e-10,rtol=0)
  if arm=='mid':ref=y
  if arm in arms[-2:]:t.testing.assert_close(y,ref,rtol=0,atol=0)
  if arm=='penalty':
   for h in m.body[:2]:h.theta.data.copy_(t.tensor([-.7,.2,.9],device=dev))
   a=m(x)[0];g=t.autograd.grad(a.square().mean(),list(m.parameters()))
   for h in m.body[:2]:h.arm='equivalent'
   b=m(x)[0];f=t.autograd.grad(b.square().mean(),list(m.parameters()))
   t.testing.assert_close(a,b,rtol=0,atol=1e-10)
   for p,q in zip(g,f):t.testing.assert_close(p,q,rtol=0,atol=1e-10)
 print('fixture passed',dev,flush=True)
@t.no_grad()
def evaluate(m,dev):
 costs=[]
 for n in names:
  f=np.load(root/f'S{n}.npz')
  x=t.tensor(f['x'],device=dev,dtype=t.long)
  start=t.tensor(f['start'],device=dev)
  out=[]
  for i in range(0,len(x),64):
   a=x[i:i+64]
   y=m(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1,reduction='none').reshape(len(a),-1)
   out.append((loss.double()*(t.arange(1,a.shape[1],device=dev)>=start[i:i+64,None])).sum(1))
  costs.append(t.cat(out).cpu().numpy())
 return np.stack(costs)
def run(seed,dev):
 x=t.tensor(np.load(root/'Sfit.npz')['x'][np.random.default_rng(seed).permutation(16384)],device=dev,dtype=t.long)
 probe=x[:16,:32];assert (probe>=0).all()
 out={}
 for arm in arms:
  m=make(arm,seed,dev)
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  path=[];hashes=[];losses=[]
  for j in range(513):
   if j in [0,32,64,128,256,384,512]:
    with t.no_grad():
     hashes.append(digest(m.parameters()))
     for h in m.body[:2]:h.track=True
     pred=m(probe)[0]
     path.append(np.stack([np.vstack([h.theta.exp().cpu().numpy() if hasattr(h,'theta') else np.ones(3),h.rms]) for h in m.body[:2]]))
     for h in m.body[:2]:h.track=False
     if j==0 and arm=='mid':ref=pred
     if j==0 and arm in arms[-2:]:assert t.equal(pred,ref)
     if j==512 and arm=='penalty':
      for h in m.body[:2]:h.arm='equivalent'
      out['error']=np.array((m(probe)[0]-pred).abs().max().item())
      assert out['error']<1e-4
      for h in m.body[:2]:h.arm=arm
   if j==512:break
   opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   a=x[j*32:j*32+32]
   y=m(a[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(y.flatten(0,1),a[:,1:].flatten(),ignore_index=-1)
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step();losses.append(loss.detach())
  out[arm]=evaluate(m,dev)
  out[arm+'path']=np.stack(path);out[arm+'hash']=np.array(hashes);out[arm+'loss']=t.stack(losses).cpu().numpy()
  print(seed,arm,hashes[-1],flush=True)
 np.savez_compressed(f'run{seed}.npz',**out)
if __name__=='__main__':
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 if len(sys.argv)==1:check('cpu')
 else:check('cuda');run(int(sys.argv[1]),'cuda')
