from context import restrict,evaluate as context_eval
import json,hashlib
from measure import observe
from base import *
from teacher import *
from calibration import evaluate
def backward(m,probe,data,arm,j):
 w,a,s,e,fold,prev=data
 condition=arm
 arm="L"
 h=first(m,w[:,:-1],t.zeros_like(a) if arm in "UM" else a,inp(a,s,arm))
 z=h.detach().requires_grad_()
 hidden=m.body[2](m.body[1](gate(m,z,probe(z).squeeze(-1),a,s,arm)))
 logits=m.vocab(hidden)
 loss=F.cross_entropy(logits.flatten(0,1),w[:,1:].flatten())
 hard=loss.detach()
 if condition!='L' and j<1024:
  q=distribution(bank,w[:,:-1],fold,prev,condition)
  head=logits
  loss=loss+.1*correction(head,w[:,1:],q)
 loss.backward()
 g=z.grad
 z.grad=None
 lab=target(a,s,e,arm)
 pred=probe(z).squeeze(-1)
 aux=F.binary_cross_entropy_with_logits(pred,lab.float())
 aux.backward()
 v=z.grad
 ng,nv=g.norm(),v.norm()
 dot=(g*v).sum()/(ng*nv).clamp_min(1e-30)
 extra=v*(.1*ng/nv)
 h.backward(g+extra if arm=='T' and j>=256 else g)
 return t.stack([hard,aux.detach(),((pred.detach()>0)==lab).float().mean(),dot,ng,nv,extra.norm()/ng.clamp_min(1e-30)])
def trainone(seed,arch,arm,stream,panels,idx,local=False):
 t.manual_seed(seed)
 m=make(192,arch,seed,'cuda')
 assert arch in ('radial','dot') and arm in ('C','L')
 if local:restrict(m)
 m.body[0].stop=arm in 'NB'
 m.body[1].stop=arm in 'NA'
 params=list(m.parameters())
 m.flag=t.nn.Parameter(t.zeros(192,device='cuda'));params.append(m.flag)
 probe=t.nn.Linear(192,1,device='cuda')
 opt=t.optim.AdamW([dict(params=params),dict(params=list(probe.parameters()))],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 rows=[];bag={"epochs":epochhash};tr=[]
 init=digest(params[:-1])
 bag['init']=init;bag['head']=digest(probe.parameters())
 for j in range(2049):
  if j in (0,32,128,512,1024,1536,2048):tr.append(digest(m.parameters()))
  if j in (0,32,128,512,1024,1536,2048):
   bag[f'dev{j}'],bag[f'score{j}'],prev=observe(m,probe,dev,panels,prev if j else None,rare)
  if j==2048:break
  lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
  if j>=1024:lr=.00011+.00009*math.cos(math.pi*(j+1-1024)/1024)
  for group in opt.param_groups:group['lr']=lr
  opt.zero_grad(set_to_none=True)
  data=[w[idx[j]] for w in stream]
  rows.append(backward(m,probe,data,arm,j))
  t.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
 bag['trace']=np.array(tr)
 bag['rows']=t.stack(rows).cpu().numpy()
 name=('l' if local else '')+f'{arch}-{seed}-{order}-{arm}.npz'
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
 return m,probe,float(bag["dev2048"][0])
def main(seed,oid):
 global order,epochhash
 order=int(oid)
 global bank,dev,rare
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 def getstream(s):
  data=[t.cat(v) for v in zip(read('newsfit',s),read('medfit',s))]
  data.extend([t.tensor(np.load('fold.npy'),device='cuda'),t.tensor(np.load('perm.npy'),device='cuda',dtype=t.long)])
  return data
 stream=getstream(seed)
 anchor=getstream(seed+200)
 assert t.equal(stream[0],anchor[0])
 w=stream[0].cpu().numpy()
 assert w.shape==(32768,151)
 rare=t.tensor(np.bincount(w[:,1:].ravel(),minlength=2046)<10,device="cuda")
 dev=(t.tensor(np.load('dev.npy'),device='cuda',dtype=t.long),t.tensor(np.load('dev-span.npy')>1,device='cuda'))
 panels=[]
 from masks import masks
 with np.load('views.npz') as f:flags=t.tensor(f['table'],device='cuda')

 assert t.equal(masks(dev[0][:,:-1],flags),dev[1])
 for chunk,active in zip(stream[0].split(512),stream[1].split(512)):
  assert t.equal(masks(chunk[:,:-1],flags),active)
 for tag,n in [('objectives',1024),('seattlecitycouncil',257),('longbeachcc',276)]:
  u=t.tensor(np.load(tag+'.npy'),device='cuda',dtype=t.long)
  assert u.shape==(n,151) and u.min()>=0 and u.max()<2046
  a=masks(u[:,:-1],flags)
  for cut in [1,2,4,8,37,75,113,149]:
   v=u.clone();v[:,cut:]=(v[:,cut:]+1)%2046
   assert t.equal(a[:,:cut],masks(v[:,:-1],flags)[:,:cut])
  panels.append((u,a))
 seeds=[(47001,47002),(49211,49212),(49213,49214),(49215,49216)][order]
 epochs=[np.random.default_rng(i).permutation(32768) for i in seeds]
 assert all(np.array_equal(np.sort(e),np.arange(32768)) for e in epochs)
 epochhash=np.array([hashlib.sha256(e.astype('<i8').tobytes()).hexdigest() for e in epochs])
 idx=t.tensor(np.concatenate(epochs).reshape(-1,32),device='cuda')
 models=[trainone(s,a,'L',u,panels,idx) for s,a,u in [(seed+200,'dot',anchor),(seed,'dot',stream),(seed,'radial',stream)]]
 models.extend(trainone(seed,a,'L',stream,panels,idx,True) for a in ('dot','radial'))
 outputs=context_eval(models,Prior([build(w,2)],"cuda"),dev,panels,flags,float(np.load('weights.npy')[order*6+seed-49201]))
 name=f'context-{seed}-{order}-L.npz'
 with open(name,'xb') as f:np.savez_compressed(f,**outputs)
 print(name,'complete',flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
