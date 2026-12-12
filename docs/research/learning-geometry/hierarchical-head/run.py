from head import *
meta=np.load("inputs.npz")
def priorloss(z,H,r):
 p=z.softmax(-1)@H
 return -(p.clamp_min(1e-30).log()*r).sum(-1).mean()
def geom(z,h,H,r):
 p=z.double().softmax(-1);mass=p@H.double()
 cond=p/mass[:,h]
 grad=p-cond*r[h]
 variance=(cond.square()*(r[h]*(1-r[h]))).sum(1)
 return t.stack([grad.square().sum(1),variance],1).mean(0).cpu().numpy()
def experiment(seed,arm):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 v=json.loads(Path('../xbyte-neural-v1/stream.json').read_text())['model']['vocab']
 words=[w for w,i in sorted(v.items(),key=lambda z:z[1]) if i>=2]
 h=tensor([ord(w[0])-256 for w in words]);H=F.one_hot(h,256).float()
 a,x,u,lab,y=data('fit')
 r=tensor(np.bincount(y.cpu().numpy(),minlength=256)).float()/len(y)
 iid=tensor(np.random.default_rng(seed+419).choice(256,len(y),p=r.cpu().numpy()))
 frames=[data(n)[0] for n in panels]
 perm=tensor(np.random.default_rng(8711).permutation(16384))
 ix=t.zeros_like(perm);ix[tensor(np.random.default_rng(71429).permutation(16384)[:8192])]=1
 lens=tensor([len(w) for w in words])
 cuts=tensor(np.load('fit.npz')['cut'])
 end=((lens[a[:,:,:128].clamp_min(0)].cumsum(-1)<=cuts[None,:,None])&(a[:,:,:128]>=0)).sum(-1)
 assert end.min()>0
 np.testing.assert_array_equal(meta['hist'],r.cpu().numpy())
 result={}
 original=np.load(f'../xbyte-marginal-v1/{arm}{seed}.npz')
 for mode in [0]:
  m=make(arm,seed,dev)
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  print('start',digest(m.parameters()),flush=True)
  for j in range(128):
   opt.param_groups[0]['lr']=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   b=perm[j*32:j*32+32];k=ix[b];w=a[k,b]
   z=m(w[:,:-1].clamp_min(0))[0]
   native=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten(),ignore_index=-1)
   inp=x[k,b];last=u[b]
   if mode in (5,6):
    last=end[k,b];inp=w[:,:128].masked_fill(t.arange(128,device=dev)>=last[:,None],0)
   q=m(inp)[0][t.arange(32,device=dev),last-1]
   if mode in (0,1,6):extra=aux(q,h,lab[k,b],y[b])[min(mode,1)]
   elif mode in (2,5):extra=priorloss(q,H,r)
   elif mode==3:extra=aux(q,h,lab[k,b],iid[b])[3]
   elif mode==4:extra=priorloss(q,H,t.ones_like(r)/256)
   else:extra=-q.log_softmax(-1).mean()
   loss=native+.025*extra
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
 m.eval().requires_grad_(False)
 frozen=digest(m.parameters());print('frozen',frozen,flush=True)
 prev=np.load(f'../xbyte-output-v1/{arm}{seed}.npz')
 proj=t.tensor(np.random.default_rng(6759).normal(size=(96,5))/math.sqrt(96),device=dev,dtype=t.float32)
 sham=h[tensor(np.random.default_rng(5052).permutation(2046))]
 init=t.tensor(np.random.default_rng(seed+997).normal(size=(102,12))/math.sqrt(102),device=dev,dtype=t.float32)
 heads=[Offset(i,h,sham,init) for i in range(2,9)]
 assert [sum(p.numel() for p in a0.parameters()) for a0 in heads]==[256]+[4296]*6
 opts=[t.optim.AdamW(a0.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False) for a0 in heads]
 def batch(j):
  b=perm[j*32:j*32+32];w=a[ix[b],b]
  z,state=m(w[:,:-1].clamp_min(0))
  return z.flatten(0,1),features(state.flatten(0,1),proj),w[:,1:].flatten()
 probe=batch(128)[1][:1024]
 logs=[]
 for j in range(128,513):
  if j in [128,192,320,512]:
   result[f's{j}']=snapshots(heads,probe,H)
   print('step',j,digest([v for a0 in heads for v in a0.parameters()]),flush=True)
  if j==512:break
  z,state,target=batch(j)
  losses=[]
  for a0,opt in zip(heads,opts):
   opt.param_groups[0]['lr']=.0011+.0009*math.cos(math.pi*(j+1-32)/480)
   loss=objective(z+a0(state),target,H,r,a0.i in [2,4,6,8])
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(a0.parameters(),1.)
   opt.step();losses.append(loss.detach())
  logs.append(t.stack(losses))
 result['train']=t.stack(logs).cpu().numpy()
 alpha=t.tensor(meta['alpha'],device=dev,dtype=t.float32)
 out=[]
 for p,n in enumerate(panels):
  comp=np.load('../xbyte-spacing-v1/'+n+'-edit.npz')
  per=[]
  for k in range(2):
   f=frames[p][k,768:]
   temp=prev['b0_128'][p,k].item()
   match=t.tensor(meta[n+str(k)],device=dev)
   native=score(m,heads,proj,f,t.ones(len(f),device=dev),match,temp,h,H,alpha,r)
   b=tensor(comp['x'][1,k])
   edited=score(m,heads,proj,b,tensor(comp['start'][1]),t.ones_like(b[:,1:]),temp,h,H,alpha,r)
   per.append(np.stack([native,edited]))
  out.append(np.stack(per));print('scored',n,flush=True)
 result['scores']=np.stack(out)
 assert digest(m.parameters())==frozen
 assert all(np.isfinite(z).all() for z in result.values())
 np.savez_compressed(f'{arm}{seed}.npz',**result)
if __name__=='__main__':experiment(int(sys.argv[1]),sys.argv[2])
