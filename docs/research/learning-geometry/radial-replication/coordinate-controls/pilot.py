from train import *
import hashlib
from intervention import inspect
def perm(name,n,seed):
 rng=np.random.default_rng([seed,47004,['newsfit','medfit','xsum','arxiv'].index(name)])
 while True:
  p=rng.permutation(n)
  if np.all(p!=np.arange(n)):return p
def read(name,seed,dev='cpu'):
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
def backward(m,probe,data,arm):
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
 ng,nv=g.double().norm(),v.double().norm()
 dot=(g*v).sum()/(ng*nv)
 extra=v*(.1*ng/nv)
 h.backward(g+extra if arm in 'TRE' else g)
 return t.stack([loss.detach(),aux.detach(),((pred.detach()>0)==lab).float().mean(),dot,ng,nv,extra.double().norm()/ng])
@t.no_grad()
def evaluate_arm(m,probe,data,arm):
 out=[]
 for w,a,s,e in zip(*(q.split(64) for q in data)):
  mark=inp(a,s,arm)
  h=first(m,w[:,:-1],a,mark)
  logits=last(m,h)
  if not out:
   ref=pooled(m,w[:,:-1],a.long()*2,5,mark)
   t.testing.assert_close(logits,ref,rtol=0,atol=0)
  y=w[:,1:]
  loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
  pred=probe(h).squeeze(-1)
  b=target(a,s,e,arm)
  v=t.stack([loss,logits.argmax(-1)==y,F.binary_cross_entropy_with_logits(pred,b.float(),reduction='none'),(pred>0)==b],-1)
  out.append(v.double().reshape(2,-1,4).sum(1))
 return t.cat(out).cpu().numpy()
def trainone(seed,arch,arm,stream,panels,idx):
 t.manual_seed(seed)
 m=make(192,arch,seed,'cpu')
 params=list(m.parameters())
 if arm in 'FS':
  m.flag=t.nn.Parameter(t.zeros(192,device='cpu'));params.append(m.flag)
 probe=t.nn.Linear(192,1,device='cpu')
 opt=t.optim.AdamW([dict(params=params),dict(params=list(probe.parameters()))],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 rows=[];bag={};tr=[]
 init=digest(m.parameters() if arm not in 'FS' else params[:-1])
 bag['init']=init;bag['head']=digest(probe.parameters())
 for j in range(2049):
  if j in (0,32,128,512,1024,1536,2048):tr.append(digest(m.parameters()))
  if j==128:
   import original
   ref={}
   original.inspect(m,probe,arm,stream,panels,first,inp,ref,j)
   inspect(m,probe,arm,stream,panels,first,inp,bag,j)
   for k in ['d128_0','d128_1']:
    for label in ['remove','f','coord','same','opposite']:
     np.testing.assert_array_equal(ref[k][:,:,list(ref['fields']).index(label)],bag[k][:,:,list(bag['fields']).index(label)])
   bag.update({'orig'+k:v for k,v in ref.items()})
  if j==128:break
  lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
  if j>=1024:lr=.00011+.00009*math.cos(math.pi*(j+1-1024)/1024)
  for group in opt.param_groups:group['lr']=lr
  opt.zero_grad(set_to_none=True)
  data=[w[idx[j]] for w in stream]
  rows.append(backward(m,probe,data,arm))
  t.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
 bag['trace']=np.array(tr)
 bag['rows']=t.stack(rows).cpu().numpy()
 assert all(np.isfinite(x).all() for k,x in bag.items() if k.startswith('p') or k=='rows')
 np.testing.assert_allclose(bag['rows'][:,-1],.1,rtol=1e-5)
 name=f'{arch}-{seed}-{arm}.npz'
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
def main(seed,arch,arms):
 t.set_num_threads(2);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 stream=[t.cat(v) for v in zip(read('newsfit',seed),read('medfit',seed))]
 panels=[[d[:256] for d in read(k,seed)] for k in ('xsum','arxiv')]
 idx=t.tensor(np.concatenate([np.random.default_rng(i).permutation(32768) for i in [47001,47002]]).reshape(-1,32),device='cpu')
 for a in arms:trainone(seed,arch,a,stream,panels,idx)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],sys.argv[3])
