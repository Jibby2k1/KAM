from study import *
def priorloss(z,H,r):
 p=z.softmax(-1)@H
 return -(p.clamp_min(1e-30).log()*r).sum(-1).mean()
def geom(z,h,H,r):
 p=z.double().softmax(-1);mass=p@H.double()
 cond=p/mass[:,h]
 grad=p-cond*r[h]
 variance=(cond.square()*(r[h]*(1-r[h]))).sum(1)
 return t.stack([grad.square().sum(1),variance],1).mean(0).cpu().numpy()
@t.no_grad()
def evaluate(m,a):
 # map calibration and comparison groups independently
 def logits(u):return m(u[:,:-1].clamp_min(0))[0]
 z=t.cat([logits(b) for b in a[:768].split(64)])
 y=a[:768,1:]
 mask=y>=0
 target=z.gather(2,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
 beta=t.tensor(1.,device=a.device)
 for _ in range(5):
  p=(z*beta).softmax(-1)
  mu=(p*z).sum(-1)
  var=(p*z.square()).sum(-1)-mu.square()
  beta=(beta-((mu-target)*mask).sum()/(var*mask).sum()).clamp(.6,1.4)
 del z,p
 out=[]
 for b in a[768:].split(64):
  z=logits(b); y=b[:,1:]
  def cost(s):return F.cross_entropy((s*z).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').reshape(len(b),-1).double().sum(1)
  out.append(t.stack([cost(1.),cost(beta),(z.argmax(-1)==y).sum(1),(y>=0).sum(1)],1))
 return t.cat(out).reshape(576,4,4).sum(1).cpu().numpy(),beta.item()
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
 result={}
 for mode in range(8):
  m=make(arm,seed,dev)
  opt=t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  for j in range(513):
   if j in [0,128,512]:
    print(mode,j,digest(m.parameters()),flush=True)
    with t.no_grad():
     b=perm[:128];k=ix[b]
     q=m(x[k,b])[0][t.arange(len(b),device=dev),u[b]-1]
     result[f'g{mode}_{j}']=geom(q,h,H,r.double())
   if j==512:break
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
  scores,temps=zip(*(evaluate(m,s) for frame in frames for s in frame))
  result[f'm{mode}']=np.stack(scores).reshape(4,2,576,4)
  result[f't{mode}']=np.array(temps).reshape(4,2)
 assert all(np.isfinite(z).all() for z in result.values())
 np.savez_compressed(f'{arm}{seed}.npz',**result)
if __name__=='__main__':experiment(int(sys.argv[1]),sys.argv[2])
