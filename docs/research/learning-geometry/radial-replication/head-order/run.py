from extra import gram,extra
from residual import install,interventions
from context import install_prior,recent_probe

import json,hashlib,time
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
def trainone(seed,arch,arm,stream,panels,idx,source=None):
 t.cuda.synchronize();start=time.monotonic()
 t.manual_seed(seed)
 m=make(width,arch,seed,'cuda')
 assert arch in ('radial','dot') and arm in ('C','L')
 install_prior(m,kind)
 shared=digest(m.parameters())
 if source:install(m,source)
 scales=[];grads=[]
 m.body[0].stop=arm in 'NB'
 m.body[1].stop=arm in 'NA'
 params=list(m.parameters())
 m.flag=t.nn.Parameter(t.zeros(width,device='cuda'));params.append(m.flag)
 probe=t.nn.Linear(width,1,device='cuda')
 opt=t.optim.AdamW([dict(params=params),dict(params=list(probe.parameters()))],lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
 rows=[];bag={"epochs":epochhash};tr=[]
 init=digest(params[:-1])
 bag['init']=init;bag['head']=digest(probe.parameters())
 bag["count"]=sum(v.numel() for v in m.parameters())
 masses=[]
 for j in range(2049):
  if j in (0,32,128,512,1024,1536,2048):tr.append(digest(m.parameters()))
  if j in (0,32,128,512,1024,1536,2048):
   masses.append(recent_probe(m,probe,dev))
   if source:scales.append(t.cat([b.scale.detach() for b in m.body[:2]]))
   bag[f'dev{j}'],bag[f'score{j}'],prev=observe(m,probe,dev,panels,prev if j else None,rare)
   from timeline import intervention
   bag[f"suppressed{j}"]=intervention(m,probe,panels[0],float(bag[f'dev{j}'][0]),bag[f'score{j}'])
   bag[f"gram{j}"]=gram(m,probe,dev)
   if source:bag[f"geometry{j}"]=m.geometry
  if j==2048:break
  lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
  if j>=1024:lr=.00011+.00009*math.cos(math.pi*(j+1-1024)/1024)
  for group in opt.param_groups:group['lr']=lr
  opt.zero_grad(set_to_none=True)
  data=[w[idx[j]] for w in stream]
  rows.append(backward(m,probe,data,arm,j))
  if source:grads.append(t.cat([b.scale.grad for b in m.body[:2]]))
  t.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
 bag['recent_mass']=t.stack(masses).cpu().numpy()
 assert np.isfinite(bag['recent_mass']).all()
 bag['trace']=np.array(tr)
 bag['rows']=t.stack(rows).cpu().numpy()
 if source:
  bag['shared']=shared
  bag['scales']=t.stack(scales).cpu().numpy()
  bag['grads']=t.stack(grads).cpu().numpy()
 t.cuda.synchronize()
 bag['fit_seconds']=time.monotonic()-start
 if source:extra(m,probe,dev,panels,rare,source,bag)
 t.cuda.synchronize()
 bag['all_seconds']=time.monotonic()-start
 name=f"{kind}-"+(source or 'l')+f'{arch}-{seed}-{order}-{arm}.npz'
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
 return m,probe,float(bag["dev2048"][0]),bag['score2048'][:,[1,3]],bag['recent_mass'][-1,:,:,0],bag['trace']
def main(seed,oid,task):
 global order,epochhash,width,kind
 order=int(oid)
 assert 0<=task<96 and seed==52901+task%12 and order==(task%48)//12
 width=192
 kind='recent'
 arch=('dot','radial')[task//48]
 global bank,dev,rare
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 def getstream(s):
  data=[t.cat(v) for v in zip(read('newsfit',s),read('medfit',s))]
  data.extend([t.tensor(np.load('fold.npy'),device='cuda'),t.tensor(np.load('perm.npy'),device='cuda',dtype=t.long)])
  return data
 stream=getstream(seed)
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
 for tag,n in [('fresh',len(np.load('fresh.npy')))]:
  u=t.tensor(np.load(tag+'.npy'),device='cuda',dtype=t.long)
  assert u.shape==(n,151) and u.min()>=0 and u.max()<2046
  a=masks(u[:,:-1],flags)
  for cut in [1,2,4,8,37,75,113,149]:
   v=u.clone();v[:,cut:]=(v[:,cut:]+1)%2046
   assert t.equal(a[:,:cut],masks(v[:,:-1],flags)[:,:cut])
  panels.append((u,a))
 from schedule import epochs as assigned
 epochs=assigned(seed,order)
 assert all(np.array_equal(np.sort(e),np.arange(32768)) for e in epochs)
 epochhash=np.array([hashlib.sha256(e.astype('<i8').tobytes()).hexdigest() for e in epochs])
 idx=t.tensor(np.concatenate(epochs).reshape(-1,32),device='cuda')
 assert len(panels)==1 and panels[0][0].shape==(1024,151)
 fit=trainone(seed,arch,'L',stream,panels,idx,None)

if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
