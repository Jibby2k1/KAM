from study import *

@t.no_grad()
def hybrids(logits,res,y,j):
 valid=y>=0
 idx=y.clamp_min(0)[:,None]
 n=valid.sum()
 def parts(z):
  z=z.double()
  a=z.gather(1,idx)
  v=z.scatter(1,idx,-t.inf)
  mass=t.sigmoid(v.logsumexp(1,keepdim=True)-a)*valid[:,None]
  return mass,v.softmax(1)
 def mix(m,q):
  return ((q.scatter(1,idx,-1.)*m)/n).float()
 (m,p),(b,q)=map(parts,logits)
 for i,(mass,prob) in enumerate([(m,p),(b,q)]):
  t.testing.assert_close(mix(mass,prob),res[i],atol=2e-9,rtol=2e-5)
  t.testing.assert_close(prob.sum(1),t.ones_like(prob[:,0]),atol=1e-10,rtol=1e-10)
 validf=valid.double()[:,None]
 # log probabilities of the true token and complement from stable softplus.
 def logs(v):
  a=v.double();gap=a.scatter(1,idx,-t.inf).logsumexp(1,keepdim=True)-a.gather(1,idx)
  return -F.softplus(gap,threshold=100.),-F.softplus(-gap,threshold=100.)
 t0,m0=logs(logits[0]);t1,m1=logs(logits[1])
 src=t.cat([t0.exp(),m0.exp()],1)*validf
 dst=t.cat([t1.exp(),m1.exp()],1)*validf
 def kl(u,v):
  return (u*(u.clamp_min(1e-200).log()-v.clamp_min(1e-200).log())).sum(1,keepdim=True).clamp_min(0.)
 budget=t.minimum(kl(src,dst),kl(p*m,q*m))
 variants=[res[0]];stats=[budget.sum()/n]
 for positional in [True,False]:
  for frac in [.5,1.]:
   def reduce(x):return x if positional else x.sum()/n
   target=reduce(frac*budget)
   def solve(x,y):
    a=t.zeros_like(target);b0=t.ones_like(target)
    for _ in range(24):
     mid=(a+b0)*.5
     small=reduce(kl(x,(1-mid)*x+mid*y))<target
     a=t.where(small,mid,a);b0=t.where(small,b0,mid)
    scale=t.where(target==0,0.,(a+b0)*.5)
    actual=kl(x,(1-scale)*x+scale*y)
    stats.extend([(reduce(actual)-target).abs().sum()/target.sum().clamp_min(1e-30),
                  (actual-frac*budget).abs().sum()/budget.sum().clamp_min(1e-30)/frac])
    return scale
   c=solve(src,dst);f=solve(m*p,m*q)
   variants.extend([mix((1-c)*m+c*b,p),mix(m,(1-f)*p+f*q)])
 return variants,t.stack(stats)
def measure(m,a,perm,ix,states,seed):
 pars=list(m.parameters());dims=[p.numel() for p in pars]
 vec=t.nn.utils.parameters_to_vector
 def norm(v):return t.stack([z.double().norm() for z in v.split(dims)])
 @t.no_grad()
 def put(v):
  for p,r in zip(pars,v.split(dims)):p.copy_(r.view_as(p))
 results=[];cosines=[];errors=[];geo=[]
 for j,pair in sorted(states.items()):
  lr=.0011+.0009*math.cos(math.pi*(j+1-32)/480)
  b=perm[32*j:32*j+32];w=a[ix[b],b]
  idx=perm[32*(j+1):32*(j+2)];nxt=a[ix[idx],idx]
  def ev():return m(w[:,:-1].clamp_min(0))[0].flatten(0,1)
  res=[];logits=[]
  for old,*_ in pair:
   put(old)
   z=ev();logits.append(z.detach())
   loss=F.cross_entropy(z,w[:,1:].flatten(),ignore_index=-1)
   res.append(t.autograd.grad(loss,z)[0].detach())
  rows=[]
  for k,(old,first,second,own) in enumerate(pair):
   put(old)
   variants,metrics=hybrids(logits[::1-2*k],res[::1-2*k],w[:,1:].flatten(),j)
   cosines.append(metrics)
   gs=[]
   for l,v in enumerate(variants):
    m.zero_grad(set_to_none=True)
    ev().backward(v)
    t.nn.utils.clip_grad_norm_(pars,1.)
    g=vec([p.grad for p in pars])
    if l==0:errors.append((g-own).double().norm()/own.double().norm())
    gs.append(g)
   with t.no_grad():
    base=old*(1-lr*.01)
    def dirs(g):
     den=(second*.95).addcmul_(g,g,value=.05).sqrt()/math.sqrt(1-.95**(j+1))+1e-8
     return (-lr/(1-.9**(j+1)))*t.lerp(first,g,.1)/den,-g/den
    fixed=norm(dirs(own)[0])
    ends=[]
    for g in gs:
     for direction in dirs(g):
      scales=fixed/norm(direction).clamp_min(1e-30)
      for p,b0,s,v in zip(pars,base.split(dims),scales.unbind(),direction.split(dims)):
       p.copy_((b0+s*v).view_as(p))
      if len(rows)%18 in (0,6,8):ends.append(vec(pars).clone())
      rows.append(F.cross_entropy(m(nxt[:,:-1].clamp_min(0))[0].flatten(0,1),nxt[:,1:].flatten(),ignore_index=-1))
   center,confidence,alternative=ends
   with t.no_grad():
    put(center)
    target=nxt[:,1:].flatten()
    def logits_next():return m(nxt[:,:-1].clamp_min(0))[0].flatten(0,1).double()
    previous=perm[32*(j-1):32*j]
    def observed():
     inputs=t.cat([w,a[ix[previous],previous]])[:,:-1]
     return m(inputs)[0].double().log_softmax(-1).reshape(2,-1,logits[0].shape[-1])
    ref=observed();prob=ref.exp()
    z0=logits_next()
    native=F.cross_entropy(z0,target,ignore_index=-1)
    logp=z0.log_softmax(1);p=logp.exp()
    residual=p.clone()
    residual[t.arange(target.numel(),device=target.device),target]-=1.
    rng=t.Generator(device=center.device).manual_seed(seed*10000+j*2+k)
    mask=t.randint(2,center.shape,device=center.device,generator=rng).float()*2-1
    deltas=[v.double()-center.double() for v in ends[1:]]
    radii=[u.norm() for u in deltas]
    vals=[]
    for sham in [False,True]:
     for i,d in enumerate(deltas):
      for r in radii:
       offset=d*(r/radii[i])
       if sham:offset=mask*offset
       for sign in [1.,-1.]:
        point=(center.double()+sign*offset).float()
        put(point)
        z=logits_next()
        loss=F.cross_entropy(z,target,ignore_index=-1)-native
        kl=(p*(logp-z.log_softmax(1))).sum()/target.numel()
        linear=(residual*(z-z0)).sum()/target.numel()
        costs=(prob*(ref-observed())).sum((1,2))/target.numel()
        vals.append(t.stack([loss,kl,linear,r,(point.double()-center.double()).norm(),*costs.unbind()]))
    geo.append(t.stack(vals).reshape(2,2,2,2,7))
  results.append(t.stack(rows).reshape(2,9,2))
 return [t.stack(q).cpu().numpy() for q in [results,cosines,errors,geo]]
