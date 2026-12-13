import copy
saved={}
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
def trainone(seed,arch,arm,stream,panels,idx):
 t.manual_seed(seed)
 m=make(192,arch,seed,'cuda')
 assert arch in ('radial','dot') and arm in ('C','L')
 m.body[0].stop=arm in 'NB'
 m.body[1].stop=arm in 'NA'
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
   bag[f'dev{j}'],bag[f'score{j}'],prev=observe(m,probe,dev,panels,prev if j else None,rare,saved.get(j))
   if arch=="dot":saved[j]=copy.deepcopy((m,probe,float(bag[f"dev{j}"][0])))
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
 if seed==46101 and arch=="dot" and arm=="L":
  with t.no_grad():
   estimator=Prior([build(stream[0].cpu().numpy(),2)],"cuda")
   scores=[]
   for x in panels[0][0].split(32):
    q=estimator.lookup(x[:,:-1],t.zeros(len(x),device=x.device,dtype=t.long)).double()
    assert (q>0).all() and (q.sum(-1)-1).abs().max()<1e-5
    q=q/q.sum(-1,keepdim=True)
    y=x[:,1:,None]
    true=q.gather(-1,y)
    rank=1+((q>true)|((q==true)&(t.arange(2046,device=x.device)<y))).sum(-1)
    scores.append(t.stack([-true.squeeze(-1).log(),rank.double().log(),(rank==1).double(),1/rank.double()]).mean(2).T)
   bag["count"]=t.cat(scores).cpu().numpy()
 name=f'{arch}-{seed}-{arm}.npz'
 with open('refs.json') as f:ref=json.load(f)[name]
 for k,h in ref.items():assert hashlib.sha256(np.asarray(bag[k]).tobytes()).hexdigest()==h,k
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
 panels=[]
 from masks import masks
 with np.load('views.npz') as f:flags=t.tensor(f['table'],device='cuda')

 for tag,n in [('objectives',1024)]:
  u=t.tensor(np.load(tag+'.npy'),device='cuda',dtype=t.long)
  assert u.shape==(n,151) and u.min()>=0 and u.max()<2046
  a=masks(u[:,:-1],flags)
  for cut in [1,2,4,8,37,75,113,149]:
   v=u.clone();v[:,cut:]=(v[:,cut:]+1)%2046
   assert t.equal(a[:,:cut],masks(v[:,:-1],flags)[:,:cut])
  panels.append((u,a))
 idx=t.tensor(np.concatenate([np.random.default_rng(i).permutation(32768) for i in [47001,47002]]).reshape(-1,32),device='cuda')
 for a in arms:
  saved.clear()
  for kind in ("dot","radial"):trainone(seed,kind,a,stream,panels,idx)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],sys.argv[3])
