from study import *
from jac import measure
@t.no_grad()
def score_loss(m,frame):
 out=[]
 for w in frame[:,768:]:
  rows=[]
  for b in w.split(32):
   y=b[:,1:]
   z=m(b[:,:-1].clamp_min(0))[0]
   loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none')
   rows.append(t.stack([loss.double().reshape(8,-1).sum(1),(y>=0).reshape(8,-1).sum(1)],1))
  out.append(t.cat(rows))
 return t.stack(out).cpu().numpy()
def run(seed,arm):
 t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
 a=tensor(np.load('fit.npy'))[None,:,:]
 assert a.shape==(1,16384,151)
 perm=tensor(np.random.default_rng(78119).permutation(16384))
 ix=t.zeros_like(perm)
 result={};tape=[];states={}
 for mode in range(2):
  m=make(arm,seed,dev);pars=list(m.parameters())
  opt=t.optim.AdamW(pars,lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
  losses=[];diag=[];comp=[]
  for j in range(513):
   if j in [0,128,256,512]:
    print(mode,j,digest(pars),flush=True)

   if j==512:break
   lr=.002*(j+1)/32 if j<32 else .0011+.0009*math.cos(math.pi*(j+1-32)/480)
   opt.param_groups[0]['lr']=lr
   b=perm[j*32:j*32+32];k=ix[b];w=a[k,b]
   z=m(w[:,:-1].clamp_min(0))[0]
   native=F.cross_entropy(z.flatten(0,1),w[:,1:].flatten(),ignore_index=-1)
   loss=native
   losses.append(native.detach())
   opt.zero_grad(set_to_none=True);loss.backward()
   t.nn.utils.clip_grad_norm_(pars,1.)
   if j<128:
    opt.step();continue
   with t.no_grad():
    old=[p.clone() for p in pars]
    if j%8==4:
     flat=t.nn.utils.parameters_to_vector
     states.setdefault(j,[]).append((flat(old),flat([opt.state[p]['exp_avg'] for p in pars]),flat([opt.state[p]['exp_avg_sq'] for p in pars]),flat([p.grad for p in pars])))
    opt.step()
    vec=t.nn.utils.parameters_to_vector
    mom=vec([opt.state[p]['exp_avg'] for p in pars])
    den=vec([opt.state[p]['exp_avg_sq'] for p in pars]).sqrt()/math.sqrt(1-.95**(j+1))+1e-8
    d=-lr/(1-.9**(j+1))*mom/den
    g=-vec([p.grad for p in pars])/den
    dims=[p.numel() for p in pars]
    norm=lambda f:t.stack([s.double().norm() for s in f.split(dims)])
    length=norm(d);gn=norm(g)
    if mode==0:tape.append(length)
    target=tape[j-128] if mode==3 else length
    proposed=[p.clone() for p in pars]
    if j<511:
     idx=perm[32*(j+1):32*(j+2)]
     nxt=a[ix[idx],idx]
     def probe():
      return F.cross_entropy(m(nxt[:,:-1].clamp_min(0))[0].flatten(0,1),nxt[:,1:].flatten(),ignore_index=-1)
     c=probe()
    if mode or j<511:
     scales=target/gn.clamp_min(1e-30)
     if mode==2:scales=(target.norm()/gn.norm()).expand_as(scales)
     for p,o,r,s in zip(pars,old,g.split(dims),scales.unbind()):
      p.copy_(o*(1-lr*.01)+s*r.view_as(p))
    if j<511:comp.append(t.stack([c,probe()]))
    if not mode:
     for p,vv in zip(pars,proposed):p.copy_(vv)
    actual=norm(vec(pars)-vec(old)*(1-lr*.01))
    diag.append(t.stack([target,actual,gn],1))
  result[f'comp{mode}']=t.stack(comp).cpu().numpy()
  result[f'loss{mode}']=t.stack(losses).cpu().numpy()
  result[f'norm{mode}']=t.stack(diag).cpu().numpy()
 assert len(states)==48
 result['cells'],result['cos'],result['error'],result['geo']=measure(m,a,perm,ix,states,seed)
 assert all(np.isfinite(z).all() for z in result.values())
 np.savez_compressed(f'{arm}{seed}.npz',**result)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
