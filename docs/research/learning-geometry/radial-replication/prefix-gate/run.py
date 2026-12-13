from extra import gram,extra
from residual import install,interventions
from context import assert_full

import json,hashlib,time
from measure import observe
from objective import objective,probe_weights
from base import *
from teacher import *
from calibration import evaluate
def backward(m,probe,data,policy,j):
 w,a,s,e,fold,prev,logcount=data
 arm="L"
 h=first(m,w[:,:-1],t.zeros_like(a) if arm in "UM" else a,inp(a,s,arm))
 z=h.detach().requires_grad_()
 hidden=m.body[2](m.body[1](gate(m,z,probe(z).squeeze(-1),a,s,arm)))
 logits=m.vocab(hidden)
 if policy=='ordinary':
  loss=F.cross_entropy(logits.flatten(0,1),w[:,1:].flatten())
  hard=loss.detach()
 else:
  loss,hard,_=objective(logits,w[:,1:],logcount,policy)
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
def trainone(seed,arch,arm,stream,panels,idx,policy):
 assert policy in ('direct','rolled','ordinary')
 source='cc'
 weights=[]
 t.cuda.synchronize();start=time.monotonic()
 t.manual_seed(seed)
 m=make(width,arch,seed,'cuda')
 assert arch in ('radial','dot') and arm in ('C','L')
 assert_full(m)
 shared=digest(m.parameters())
 if source:install(m,source)
 if scope_name=="local":
  for b in m.body[:2]:
   b.future.logical_or_(t.ones_like(b.future).tril(-3))
   i=t.arange(len(b.future),device=b.future.device)
   assert t.equal(b.future,(i[:,None]<i[None,:])|(i[:,None]-i[None,:]>2))
 else:assert scope_name=="full"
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
 for j in range(4097):
  if j in (0,32,128,512,1024,1536,2048,3072,4096):tr.append(digest(m.parameters()))
  if j in (0,32,128,512,1024,1536,2048,3072,4096):
   weights.append(probe_weights(m,probe,stream,'direct' if policy=='ordinary' else policy))
   if source:scales.append(t.cat([b.scale.detach() for b in m.body[:2]]))
   bag[f'dev{j}'],bag[f'score{j}'],prev=observe(m,probe,dev,panels,prev if j else None,rare)
   bag[f"gram{j}"]=gram(m,probe,dev)
   if source:bag[f"geometry{j}"]=m.geometry
  if j in (2048,4096) and source:
   aux={'dev2048':bag[f'dev{j}'],'score2048':bag[f'score{j}']}
   extra(m,probe,dev,panels,rare,source,aux)
   for k in ('alt','altdev','sensitivity'):
    if k in aux:bag[k+str(j)]=aux[k]
  if j==4096:break
  lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
  if j>=512:lr=.00011+.00009*math.cos(math.pi*(j+1-512)/512)
  if j>=1024:lr=.00011+.00009*math.cos(math.pi*(j%1024+1)/1024)
  for group in opt.param_groups:group['lr']=lr
  opt.zero_grad(set_to_none=True)
  data=[w[idx[j]] for w in stream]
  rows.append(backward(m,probe,data,policy,j))
  if source:grads.append(t.cat([b.scale.grad for b in m.body[:2]]))
  t.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
 bag['weights']=t.stack(weights).cpu().numpy()
 bag['oof_sha']=hashlib.sha256(stream[-1].cpu().numpy().astype('<f8').tobytes()).hexdigest()
 bag['trace']=np.array(tr)
 bag['rows']=t.stack(rows).cpu().numpy()
 if source:
  bag['shared']=shared
  bag['scales']=t.stack(scales).cpu().numpy()
  bag['grads']=t.stack(grads).cpu().numpy()
 t.cuda.synchronize()
 bag['fit_seconds']=time.monotonic()-start

 t.cuda.synchronize()
 bag['all_seconds']=time.monotonic()-start
 name=f"{scope_name}-"+policy+f'{arch}-{seed}-{order}-{arm}.npz'
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
 beta=bag['altdev4096' if source=='ss' else 'dev4096'][0]
 ref=bag['alt4096' if source=='ss' else 'score4096'][:,[1,3,2,4]]
 return m,probe,float(beta),ref
def main(seed,oid,task):
 global order,epochhash,width,scope_name
 order=int(oid)
 assert 0<=task<48 and seed==50411+task%6 and order==(task%24)//6
 width=192;scope_name='local'
 arch=('dot','radial')[(task%48)//24]
 global bank,dev,rare
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 def getstream(s):
  data=[t.cat(v) for v in zip(read('newsfit',s),read('medfit',s))]
  data.extend([t.tensor(np.load('fold.npy'),device='cuda'),t.tensor(np.load('perm.npy'),device='cuda',dtype=t.long)])
  return data
 stream=getstream(seed)
 oof=np.load('crossfit.npy')
 assert oof.shape==(32768,150) and oof.dtype==np.float64 and np.isfinite(oof).all() and oof.max()<=0
 stream.append(t.tensor(oof,device='cuda'))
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
 seeds=range(50421+4*order,50425+4*order)
 epochs=[np.random.default_rng(i).permutation(32768) for i in seeds]
 assert all(np.array_equal(np.sort(e),np.arange(32768)) for e in epochs)
 epochhash=np.array([hashlib.sha256(e.astype('<i8').tobytes()).hexdigest() for e in epochs])
 idx=t.tensor(np.concatenate(epochs).reshape(-1,32),device='cuda')
 from mix import save
 assert len(panels)==1 and panels[0][0].shape==(1024,151)
 pair=[trainone(seed,arch,'L',stream,panels,idx,source) for source in ('direct','rolled','ordinary')]
 rfc=t.as_tensor(np.load('rfc.npy'),device='cuda',dtype=t.long)
 assert rfc.shape==(1024,151)
 save(task,w,dev[0].cpu().numpy(),panels[0],pair,(dev[1],(rfc,masks(rfc[:,:-1],flags))))
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
