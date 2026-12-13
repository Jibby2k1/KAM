import ceiling
import history
import dispersion as ds
from record import record
from extra import extra
from base import *
from prior import Prior,build
def weight(c,n):
 lo=0.;hi=1.
 for _ in range(55):
  a=(lo+hi)/2
  if ((n-c)/(a*n+(1-a)*c)).mean()>0:lo=a
  else:hi=a
 return (lo+hi)/2
def fit(v):
 c,n,b=v[:,:3].T
 x=v[:,3:]
 mu=x.mean(0);sd=x.std(0).clamp_min(1e-8)
 x=t.cat([t.ones_like(c[:,None]),(x-mu)/sd],1)
 w=t.zeros(x.shape[1],dtype=x.dtype,requires_grad=True)
 opt=t.optim.Adam([w],lr=.05)
 for _ in range(300):
  opt.zero_grad()
  a=(x@w).sigmoid()
  loss=-((1-a)*c+a*n).log().mean()+.0005*w.square().sum()
  loss.backward();opt.step()
 return t.cat([t.tensor([weight(c,n),weight(b,n)],dtype=x.dtype),mu,sd,w.detach()])
def score(v,coef):
 c,n,b=v[:,:3].T
 a,d=coef[:2]
 z=coef[10]+((v[:,3:]-coef[2:6])/coef[6:10])@coef[11:]
 p=z.sigmoid()
 return -t.stack([c,n,b,(c+n)/2,c*(1-a)+n*a,c*(1-p)+n*p,b*(1-d)+n*d],1).log()
@t.no_grad()
def measure(m,data,arm):
 out=[]
 for w,a in zip(*(q.split(32) for q in data[:2])):
  x=w[:,:-1];y=w[:,1:,None]
  z=last(m,first(m,x,a,None)+a[...,None]*m.flag).double()
  p=bank.lookup(x,t.full_like(x[:,0],4)).double()
  p=p/p.sum(-1,keepdim=True)
  def pick(u):return u.gather(-1,y).squeeze(-1)
  if arm in 'LF':
   b=other.lookup(x,t.zeros_like(x[:,0])).double()
   q=z.softmax(-1)
   def H(r):return -(r*r.log()).sum(-1)
   code=1+x[:,:-1]*2046+x[:,1:]
   k=t.cat([one[x[:,:1]],two[code]],1)
   r=[pick(p),pick(q),pick(b)/b.sum(-1),H(p),H(q),.5*(p-q).abs().sum(-1),k.double().log1p()]
  elif arm in 'RZ':
   mean=(p*z).sum(-1)
   u=z-mean[...,None]
   kl=(p.log()+u).logsumexp(-1)
   loss=-pick(p).log()-pick(u)+kl
   t.testing.assert_close(loss,-pick((p.log()+z).log_softmax(-1)),atol=1e-10,rtol=1e-10)
   r=[loss,pick(u),kl,.5*(p*u.square()).sum(-1)]
  else:r=[-pick(z.log_softmax(-1))]
  out.append(t.stack(r,-1).flatten(0,1).cpu())
 return t.cat(out)
def backward(m,probe,data,arm,j):
 w,a,s,e,fold=data
 residual=arm in "RZ"
 arm="L"
 h=first(m,w[:,:-1],t.zeros_like(a) if arm in "UM" else a,inp(a,s,arm))
 z=h.detach().requires_grad_()
 logits=last(m,gate(m,z,probe(z).squeeze(-1),a,s,arm))
 if residual:logits=logits+bank.lookup(w[:,:-1],fold).log()
 loss=F.cross_entropy(logits.flatten(0,1),w[:,1:].flatten())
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
 return t.stack([loss.detach(),aux.detach(),((pred.detach()>0)==lab).float().mean(),dot,ng,nv,extra.norm()/ng.clamp_min(1e-30)])
def trainone(seed,arch,arm,stream,panels,idx):
 t.manual_seed(seed)
 m=make(192,arch,seed,'cuda')
 if arm in 'ZV':
  with t.no_grad():
   for par in m.vocab.parameters():par.zero_()
 if arm=='F':
  for block in m.body[:2]:block.future.logical_or_(t.ones_like(block.future).tril(-3))
 params=list(m.parameters())
 if arm not in 'BU':
  m.flag=t.nn.Parameter(t.zeros(192,device='cuda'));params.append(m.flag)
 probe=t.nn.Linear(192,1,device='cuda')
 opt=t.optim.AdamW([dict(params=params),dict(params=list(probe.parameters()))],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 rows=[];bag={};tr=[]
 init=digest(m.parameters() if arm in 'BU' else params[:-1])
 bag['init']=init;bag['head']=digest(probe.parameters())
 for j in range(2049):
  if j in (0,32,128,512,1024,1536,2048):tr.append(digest(m.parameters()))
  if j in (0,128,512,1024,2048) and arm in "RZ":
   bag[f'curve{j}']=measure(m,[q[:32] for q in devdata],arm).mean(0).numpy()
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
 assert all(np.isfinite(x).all() for k,x in bag.items() if k.startswith('p') or k=='rows')
 np.testing.assert_allclose(bag['rows'][1:,-1],.1,rtol=1e-5)
 name=f'{arch}-{seed}-{arm}.npz'
 if arm=='L':
  with np.load('../xpieceoutside-v1/'+name) as ref:
   for key in ('trace','init','head','rows'):np.testing.assert_array_equal(bag[key],ref[key])
 if arm in 'LF':
  devv=measure(m,devdata,arm);coef=fit(devv);bag['coef']=coef.numpy()
 with np.load('../xpieceresid-v1/'+name) as old:
  for key in bag:np.testing.assert_array_equal(bag[key],old[key])
 with np.load(f'../xpieceresid-v1/{arch}-{seed}-L.npz') as control:refcoef=t.tensor(control['coef'])
 bag["devphase"]=ds.development(devv)
 for i,panel in enumerate(panels):
  v=measure(m,panel,arm)
  bag[f"pre{i}"],bag[f"path{i}"]=record(v,coef)
  bag[f"diag{i}"]=ds.compute(*ds.inputs(v),bag["devphase"],coef[1].item())
  bag[f"episode{i}"],bag[f"weight{i}"]=history.compare(*history.arrange(*ds.inputs(v),i),coef[1].item())
  bag[f"bound{i}"],bag[f"common{i}"]=ceiling.measures(*history.arrange(*ds.inputs(v),i))
  alt,bins=extra(v,coef,refcoef)
  bag['cross'+str(i)]=alt.reshape(-1,4800,5).mean(1).numpy()
  bag['bins'+str(i)]=bins.numpy()
  v=score(v,coef)
  bag['panel'+str(i)]=v.reshape(-1,4800,7).mean(1).numpy()
 assert all(np.isfinite(x).all() for k,x in bag.items() if k not in ('init','head','trace'))
 with np.load('../xpiecehistory-v1/'+name) as old:
  for key in old.files:np.testing.assert_array_equal(bag[key],old[key])
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
def main(seed,arch,arms):
 global bank,other,one,two,devdata
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 stream=[t.cat(v) for v in zip(read('newsfit',seed),read('medfit',seed))]
 w=stream[0].cpu().numpy();labels=np.load('fold.npy')
 assert w.shape==(32768,151) and labels.shape==(32768,)
 stream.append(t.tensor(labels,device='cuda'))
 bank=Prior([build(w[labels!=i]) for i in range(4)]+[build(w)],'cuda')
 other=Prior([build(w,2)],'cuda')
 one=t.tensor(np.bincount(w[:,:-1].ravel(),minlength=2046),device='cuda')
 two=t.tensor(np.bincount((1+w[:,:-2]*2046+w[:,1:-1]).ravel(),minlength=2046**2+1),device='cuda')
 devdata=[t.tensor(np.load('dev.npy'),device='cuda',dtype=t.long),t.tensor(np.load('dev-span.npy')>1,device='cuda')]
 panels=[[t.tensor(np.load(k+'.npy'),device='cuda',dtype=t.long),t.tensor(np.load(k+'-span.npy')>1,device='cuda')] for k in ('wire','reviews','xsum','arxiv','c4')]
 idx=t.tensor(np.concatenate([np.random.default_rng(i).permutation(32768) for i in [47001,47002]]).reshape(-1,32),device='cuda')
 for a in arms:trainone(seed,arch,a,stream,panels,idx)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],sys.argv[3])
