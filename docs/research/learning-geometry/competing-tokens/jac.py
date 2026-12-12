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
 rng=np.random.default_rng(7721+j)
 order=np.flatnonzero(valid.cpu().numpy());ix=np.arange(len(y));ix[order]=rng.permutation(order)
 # Rotate ranks after removing target coordinate.
 cols=t.arange(q.size(1),device=q.device)[None,:]
 rank=(cols-(cols>idx).long()+997)%(q.size(1)-1)
 alt=q.gather(1,rank+(rank>=idx).long()).scatter(1,idx,0.)
 t.testing.assert_close(alt.sum(1),t.ones_like(alt[:,0]),atol=1e-10,rtol=1e-10)
 z,h=[(v.double()-v.double().mean(1,keepdim=True))*valid[:,None] for v in logits]
 beta=((z*h).sum()/z.square().sum()).clamp(.1,10.)
 base=[res[0],mix(b,p),mix(m,q),res[1]]
 norms=t.stack([v.double().norm() for v in base])
 variants=base+[v*(norms[0]/u) for v,u in zip(base[1:],norms[1:])]
 variants.extend([mix(b[tensor(ix)],p),mix(m,alt),mix(*parts(beta*z))])
 return variants,t.cat([norms,beta[None]])
def measure(m,a,perm,ix,states):
 pars=list(m.parameters());dims=[p.numel() for p in pars]
 vec=t.nn.utils.parameters_to_vector
 def norm(v):return t.stack([z.double().norm() for z in v.split(dims)])
 @t.no_grad()
 def put(v):
  for p,r in zip(pars,v.split(dims)):p.copy_(r.view_as(p))
 results=[];cosines=[];errors=[]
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
    for g in gs:
     for direction in dirs(g):
      scales=fixed/norm(direction).clamp_min(1e-30)
      for p,b0,s,v in zip(pars,base.split(dims),scales.unbind(),direction.split(dims)):
       p.copy_((b0+s*v).view_as(p))
      rows.append(F.cross_entropy(m(nxt[:,:-1].clamp_min(0))[0].flatten(0,1),nxt[:,1:].flatten(),ignore_index=-1))
  results.append(t.stack(rows).reshape(2,10,2))
 return [t.stack(q).cpu().numpy() for q in [results,cosines,errors]]
