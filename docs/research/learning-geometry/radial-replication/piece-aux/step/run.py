from train import *
import hashlib
def perm(name,n,seed):
 rng=np.random.default_rng([seed,47004,['newsfit','medfit'].index(name)])
 while True:
  p=rng.permutation(n)
  if np.all(p!=np.arange(n)):return p
def read(name,seed,dev='cuda'):
 assert name in ('newsfit','medfit')
 u=np.load(name+'-span.npy')
 w=np.load(name+'.npy')[-len(u):].astype(np.int64)
 a=u>1
 s=a[perm(name,len(u),seed)]
 assert np.array_equal(s.sum(0),a.sum(0))
 rng=np.random.default_rng(47005)
 priority=rng.permutation(2046)[w[:,:-1]]
 key=priority+rng.random(a.shape)
 e=key<np.partition(key.ravel(),a.sum())[a.sum()]
 assert e.sum()==a.sum()
 return [t.tensor(z,device=dev) for z in (w,a,s,e)]
def first(m,x,active,mark):
 l=active.long()*2
 e=m.embed(x)
 pos=t.arange(x.size(1),device=x.device)

 for lag in range(1,5):
  index=pos-lag
  index=index.expand_as(x)
  piece=x.gather(1,index.clamp(0,x.size(1)-1))
  e=e+t.roll(m.embed(piece),38*lag,-1)*(l>lag).unsqueeze(-1)
 e=e/l.clamp_min(1).float().sqrt().unsqueeze(-1)
 v=e
 if mark is not None:v=v+mark[...,None]*m.flag
 return m.body[0](v+m.pos[:x.size(1)])
def last(m,h):return m.vocab(m.body[2](m.body[1](h)))
def target(a,s,e,arm):return s if arm=='R' else e if arm=='E' else a
def inp(a,s,arm):return a if arm=='F' else s if arm=='S' else None
def backward(m,probe,data,arm,use_aux=True):
 w,a,s,e=data
 h=first(m,w[:,:-1],a,inp(a,s,arm))
 z=h.detach().requires_grad_()
 loss=F.cross_entropy(last(m,z).flatten(0,1),w[:,1:].flatten())
 loss.backward()
 g=z.grad
 z.grad=None
 lab=target(a,s,e,arm)
 pred=probe(z).squeeze(-1)
 aux=F.binary_cross_entropy_with_logits(pred,lab.float())
 aux.backward()
 v=z.grad
 ng,nv=g.norm(),v.norm()
 dot=(g*v).sum()/(ng*nv)
 extra=v*(.1*ng/nv)
 h.backward(g+extra if use_aux and arm in 'TRE' else g)
 return t.stack([loss.detach(),aux.detach(),((pred.detach()>0)==lab).float().mean(),dot,ng,nv,extra.norm()/ng])
from copy import deepcopy
from pathlib import Path
STEPS=(0,1,7,31,63,127)
FIELDS=('cos','native_len','actual_len','matched_len','step_cos','native_clip_input','actual_clip_input',
        'before','native','actual','matched','next_before','next_native','next_actual','next_matched',
        'linear','linear_matched','next_linear','next_linear_matched','next_f32','same_f32')

def batchloss(m,data):
 w,a,_,_=data
 z=last(m,first(m,w[:,:-1],a,None)).flatten(0,1)
 y=w[:,1:].flatten()
 return F.cross_entropy(z.double(),y),F.cross_entropy(z,y)

def flat(xs):
 return t.cat([x.detach().reshape(-1) for x in xs]).double()

def copied(state):
 m,p,opt=state
 c,q,o=deepcopy(state)
 for old,new,group in zip((m,p),(c,q),o.param_groups):
  for a,b,g in zip(old.parameters(),new.parameters(),group['params']):
   assert b is g and a.data_ptr()!=b.data_ptr() and t.equal(a,b)
   assert opt.state.get(a,{}).keys()==o.state.get(b,{}).keys()
   for k,v in opt.state.get(a,{}).items():
    u=o.state[b][k]
    assert u.data_ptr()!=v.data_ptr() and t.equal(u,v)
 return c,q,o

def update(state,data,arm,aux=True,audit=False):
 m,p,opt=state
 opt.zero_grad(set_to_none=True)
 r=backward(m,p,data,arm,aux)
 g=flat(q.grad for q in m.parameters()) if audit else None
 norm=t.nn.utils.clip_grad_norm_(list(m.parameters()),1.)
 opt.step()
 return r,g,norm

def inspect_step(state,data,nxt,arm):
 m,p,opt=state
 native=copied(state)
 sham=copied(state)
 start=flat(m.parameters())
 before,_=batchloss(m,data)
 before=before.detach()
 nxtloss,next32=batchloss(m,nxt)
 ng=flat(t.autograd.grad(next32,list(m.parameters())))
 nxtloss=nxtloss.detach()
 nr,g,norm=update(native,data,arm,False,True)
 sr,_,_=update(sham,data,arm)
 ar,_,anorm=update(state,data,arm)
 assert t.equal(sr,ar) and t.equal(nr,ar)
 for own,other in zip(opt.param_groups,sham[2].param_groups):
  for a,b in zip(own['params'],other['params']):
   assert t.equal(a,b)
   for key,value in opt.state[a].items():assert t.equal(value,sham[2].state[b][key])
 with t.no_grad():
  real=flat(m.parameters())-start
  plain=flat(native[0].parameters())-start
  ln,la=plain.norm(),real.norm()
  assert min(ln,la)>0
  adjusted=real*(ln/la)
  # Select only the common scale, with no dependence on losses.
  intended=start+adjusted
  def realized(f):return ((start+adjusted*f).float().double()-start).norm()
  if abs(realized(1.)/ln-1)>1e-5:
   lo,hi=.999,1.001
   assert realized(lo)<=ln<=realized(hi)
   for _ in range(32):
    f=(lo+hi)/2
    if realized(f)>ln:hi=f
    else:lo=f
   intended=start+adjusted*min((lo,hi),key=lambda f:float(abs(realized(f)-ln)))
  pos=0
  for q in sham[0].parameters():
   q.copy_(intended[pos:pos+q.numel()].view_as(q))
   pos+=q.numel()
  matched=flat(sham[0].parameters())-start
  assert pos==start.numel()
  t.testing.assert_close(matched.norm(),ln,rtol=1e-5,atol=0)
  now=[batchloss(u[0],data) for u in [native,state,sham]]
  future=[batchloss(u[0],nxt) for u in [native,state,sham]]
  vals=[ar[3],ln,la,matched.norm(),(plain@real)/(ln*la),norm,anorm,
        before,*[v[0] for v in now],nxtloss,*[v[0] for v in future],
        g@(real-plain),g@(matched-plain),ng@(real-plain),ng@(matched-plain),
        future[1][1]-future[0][1],now[1][1]-now[0][1]]
  assert len(vals)==len(FIELDS)
  return ar,t.stack(vals)

def compare(bag,ref):
 for k in ('init','head'):np.testing.assert_array_equal(bag[k],ref[k])
 np.testing.assert_array_equal(bag['trace'],ref['trace'][:3])
 np.testing.assert_array_equal(bag['rows'],ref['rows'][:128])

def train(seed,arch,arm,stream,idx):
 t.manual_seed(seed)
 m=make(192,arch,seed,'cuda')
 probe=t.nn.Linear(192,1,device='cuda')
 opt=t.optim.AdamW([dict(params=list(m.parameters())),dict(params=list(probe.parameters()))],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 state=(m,probe,opt)
 bag=dict(init=digest(m.parameters()),head=digest(probe.parameters()),fields=np.array(FIELDS),steps=np.array(STEPS))
 rows=[];diag=[];trace=[]
 batch=lambda j:[w[idx[j]] for w in stream]
 for j in range(128):
  if j in (0,32):trace.append(digest(m.parameters()))
  lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  for group in opt.param_groups:group['lr']=lr
  if j in STEPS:
   r,d=inspect_step(state,batch(j),batch(j+1),arm)
   diag.append(d)
  else:r,_,_=update(state,batch(j),arm)
  rows.append(r)
 trace.append(digest(m.parameters()))
 bag.update(rows=t.stack(rows).cpu().numpy(),diag=t.stack(diag).cpu().numpy(),trace=np.array(trace))
 assert np.isfinite(bag['diag']).all() and np.isfinite(bag['rows']).all()
 fn=f'{arch}-{seed}-{arm}.npz'
 ref=Path('../xpieceaux-v1b')/fn
 bag['verified']=ref.is_file()
 if ref.is_file():
  with np.load(ref,allow_pickle=False) as z:compare(bag,z)
 with open(fn,'xb') as f:np.savez_compressed(f,**bag)
 print(fn,'sham exact, prior verified:',bag['verified'],flush=True)

if __name__=='__main__':
 seed=int(sys.argv[1]);arch=sys.argv[2]
 assert seed in range(46101,46104) and arch in ('dot','radial')
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 stream=[t.cat(v) for v in zip(read('newsfit',seed),read('medfit',seed))]
 idx=t.tensor(np.random.default_rng(47001).permutation(32768).reshape(-1,32),device='cuda')
 for arm in 'TRE':train(seed,arch,arm,stream,idx)
