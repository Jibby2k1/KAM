from compare import study
from step import pretend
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
def trainone(seed,arch,arm,stream,panels,idx):
 t.manual_seed(seed)
 m=make(192,arch,seed,'cuda')
 assert arch in ['dot','radial'] and arm=='I'
 m.body[0].swap_mode=arm;diagnostics=[];obs=[];errors=[];stages=[];effects=[]
 params=list(m.parameters())
 m.flag=t.nn.Parameter(t.zeros(192,device='cuda'));params.append(m.flag)
 probe=t.nn.Linear(192,1,device='cuda')
 opt=t.optim.AdamW([dict(params=params),dict(params=list(probe.parameters()))],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 rows=[];bag={};tr=[]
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
  rows.append(backward(m,probe,data,'C',j))
  obs.append(m.body[0].observation)
  diagnostics.append(m.body[0].record)
  block=m.body[0]
  p=block.qkv.weight
  w=p.detach()[192:384]
  grad=p.grad[192:384]
  g=block.candidates
  rel=(grad-g[2]).norm()/grad.norm().clamp_min(1e-30)
  norm=t.nn.utils.clip_grad_norm_(params,1.)
  rate=(1./(norm+1e-6)).clamp_max(1.)
  patch=[] if j>=1536 and (j+1)%32==0 else None
  expected,v=pretend(w,opt.state.get(p,{}),g[:2],j,lr,rate,grad,patch)
  stages.append(v)
  opt.step()
  if patch is not None:effects.append(study(m,probe,dev,panels,patch,seed,j+1,arch=='radial'))
  errors.append(t.stack([rel,(expected-w).abs().max(),rate]))
 bag['effects']=t.stack(effects).cpu().numpy()
 assert bag['effects'].shape==(16,2 if arch=='radial' else 1,6,2,3,4) and np.isfinite(bag['effects']).all()
 bag['stages']=t.stack(stages).cpu().numpy()
 bag['errors']=t.stack(errors).cpu().numpy()
 assert np.isfinite(bag['stages']).all() and np.isfinite(bag['errors']).all()
 assert (bag['errors'][:,:2].max(0)<=[1e-5,2e-7]).all(),bag['errors'].max(0)
 bag['tap']=t.stack(obs).cpu().numpy()
 assert np.isfinite(bag['tap']).all()
 bag['trace']=np.array(tr)
 bag['geometry']=t.stack(diagnostics).cpu().numpy()
 assert np.isfinite(bag['geometry']).all()
 assert bag['geometry'][:,8].max()<1e-4,bag['geometry'][:,8].max()
 bag['rows']=t.stack(rows).cpu().numpy()
 name=f'{arch}-{seed}-{arm}.npz'
 with np.load(f'../xpiecemarginal-v1/{arch}-{seed}-C.npz') as ref:
  for key in ('init','head'):np.testing.assert_array_equal(bag[key],ref[key])
  assert bag['trace'][0]==ref['trace'][0]
  np.testing.assert_array_equal(bag['rows'][0,:3],ref['rows'][0,:3])
  if arm=='I':
   for key in ('trace','rows'):np.testing.assert_array_equal(bag[key],ref[key])
   for j in (0,1024,2048):assert bag[f'dev{j}'][0]==ref[f'scale{j}']
  else:assert bag['trace'][1]!=ref['trace'][1]
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
def main(seed,arch,arms):
 global bank,dev,rare
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 stream=[t.cat(v) for v in zip(read('newsfit',seed),read('medfit',seed))]
 w=stream[0].cpu().numpy();labels=np.load('fold.npy')
 assert w.shape==(32768,151) and labels.shape==(32768,)
 rare=t.tensor(np.bincount(w[:,1:].ravel(),minlength=2046)<10,device="cuda")
 stream.append(t.tensor(labels,device='cuda'))
 stream.append(t.tensor(np.load('perm.npy'),device='cuda',dtype=t.long))
 bank=Prior([build(w[labels!=i],2) for i in range(4)],'cuda')
 bank.freq=t.tensor(marginal(w,labels),device='cuda')
 dev=(t.tensor(np.load('dev.npy'),device='cuda',dtype=t.long),t.tensor(np.load('dev-span.npy')>1,device='cuda'))
 panels=[[t.tensor(np.load(k+'.npy')[:256],device='cuda',dtype=t.long),t.tensor(np.load(k+'-span.npy')[:256]>1,device='cuda')] for k in ('wire','reviews','xsum','arxiv','c4')]
 from masks import masks
 with np.load('views.npz') as f:flags=t.tensor(f['table'],device='cuda')

 for tag,n in zip(['denver','king','alameda','openstax'],[365,112,139,880]):
  u=t.tensor(np.load(tag+'.npy'),device='cuda',dtype=t.long)
  assert u.shape==(n,151) and u.min()>=0 and u.max()<2046
  a=masks(u[:,:-1],flags)
  v=u.clone();v[:,75:]=0
  assert t.equal(a[:,:75],masks(v[:,:-1],flags)[:,:75])
  panels.append((u,a))
 idx=t.tensor(np.concatenate([np.random.default_rng(i).permutation(32768) for i in [47001,47002]]).reshape(-1,32),device='cuda')
 for a in arms:trainone(seed,arch,a,stream,panels,idx)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],sys.argv[3])
