from null import controls
from train import *
def geometry(h,w):
 x=h.double().flatten(0,1)
 mu=x.mean(0)
 cov=(x-mu).T@(x-mu)/len(x)
 L=t.linalg.cholesky(.95*cov+.05*cov.diag().mean()*t.eye(len(mu),device=x.device,dtype=x.dtype))
 v=L.T@w.double().flatten()
 u=v/v.norm()
 r=t.tensor(np.random.default_rng(48102).normal(size=(16,len(v))),device=x.device)
 r=F.normalize(r-(r@u)[:,None]*u,dim=1)
 U=t.cat((u[None],r))
 assert (r@u).abs().max()<1e-10
 return mu,L,U@L.T,v.norm()
def donors(x,a):
 out=np.zeros((len(x),3),int)
 for token in np.unique(x):
  ix=np.flatnonzero(x==token)
  for i in ix:
   if i%4:continue
   for k in (1,2):
    opts=ix[((a[ix]==a[i])==(k==1))&(ix!=i)]
    if not len(opts):break
    out[i,k]=opts[np.argmin((opts-i)%len(x))]
   else:out[i,0]=1
 return out[::4]
@t.no_grad()
def edit(m,probe,geo,h,w,a,pos=95):
 mu,L,D,sigma=geo
 device=h.device
 donor=t.tensor(donors(w[:,pos].cpu().numpy(),a[:,pos].cpu().numpy()),device=device)
 z=t.linalg.solve_triangular(L,(h[:,pos].double()-mu).T,upper=False).T
 coord=(h[:,pos].double()-mu)@probe.weight.flatten().double()/sigma
 h=h[::4].contiguous()
 n=len(h)
 x=h[:,pos].double()
 y=w[::4,pos+1:pos+3]
 c=coord[::4]
 def logits(x):
  tmp=h.clone();tmp[:,pos]=x.float()
  return m.vocab(m.body[2](m.body[1](tmp)[:,pos:pos+2])).double()
 orig=logits(x)
 lp=orig.log_softmax(-1);p=lp.exp()
 def var(v):
  return (p*(v-(p*v).sum(-1,keepdim=True)).square()).sum(-1)
 def curve(d,r,check=False):
  b,e=logits(x+d*r),logits(x-d*r)
  v=var((b-e)/(2*r))
  if check:return v,(p*(2*lp-b.log_softmax(-1)-e.log_softmax(-1))).sum(-1)/(r*r)
  return v
 f,kl=curve(D[0],.05,True)
 small=curve(D[0],.025)
 u=L.T@probe.weight.double().flatten()/sigma
 rng=t.tensor(np.random.default_rng(48102).normal(size=(16,len(u))),device=device)
 eligible,vp,vm=controls(z[::4],u,rng)
 ds=[vp@L.T,vm@L.T]
 pairs=t.stack([t.stack([curve(d,.05) for d in side.unbind(1)],2) for side in ds])
 g=pairs.mean(0)
 i=(g.clamp_min(1e-25).log()-f.clamp_min(1e-25).log()[...,None]).abs().argmin(-1)
 best=g.gather(2,i[...,None]).squeeze(-1)
 def value(diff):
  dx=diff.float().double()
  log=logits(x+dx)
  new=log.log_softmax(-1)
  delta=(lp-new).gather(2,y[...,None]).squeeze(-1)
  acc=(log.argmax(-1)==y).double()-(orig.argmax(-1)==y).double()
  return delta,acc
 def both(s):return s[:,None].expand(n,2)
 data=dict(f=f,half=small,kl=kl,best=best,random=g.mean(2),support=both(donor[:,0]),coord=both(c),marker=both(a[::4,pos]),sigma=t.ones_like(f)*sigma)
 def put(key,diff):
  data[key],data[key+'_acc']=value(diff)
  move=t.linalg.solve_triangular(L,diff.T,upper=False).T
  data[key+'_radius']=both((z[::4]+move).norm(dim=1)-z[::4].norm(dim=1))
  data[key+'_odds']=both(diff@probe.weight.double().flatten())
 rm=-c[:,None]*D[0]
 put('remove',rm)
 assert ((x+rm-mu)@probe.weight.flatten().double()).abs().max()<1e-7
 restored=h.clone();restored[:,pos]=(x+rm).float();restored[:,pos]=h[:,pos]
 assert t.equal(orig,logits(restored[:,pos])) and t.equal(orig,logits(x+0*rm))
 for j,key in [(1,'same'),(2,'opposite')]:
  put(key,(coord[donor[:,j]]-c)[:,None]*D[0])
 data['eligible']=both(eligible)
 for sign,key in [(0,'plus'),(1,'minus')]:
  for j in range(16):data[key+str(j)]=pairs[sign,:,:,j]
  for k in range(2):
   diff=-c[:,None]*ds[sign][t.arange(n,device=device),i[:,k]]
   put('tmp',diff)
   for suffix in ('','_acc','_radius','_odds'):
    data.setdefault(key+suffix,t.empty_like(f))[:,k]=data.pop('tmp'+suffix)[:,k]
   rounded=(x+diff.float().double()).float().double()-x
   move=t.linalg.solve_triangular(L,rounded.T,upper=False).T
   for suf,err in [('length_err',move.norm(dim=1)-c.abs()),('radius_err',(z[::4]+move).norm(dim=1)-z[::4].norm(dim=1)-data['remove_radius'][:,k]),('odds_err',rounded@probe.weight.double().flatten())]:
    data.setdefault(key+'_'+suf,t.empty_like(f))[:,k]=err
 out=t.stack(list(data.values()),-1)
 assert t.isfinite(out).all()
 return list(data),out.cpu().numpy()
@t.no_grad()
def inspect(m,probe,arm,stream,panels,first,inp,bag,j):
 def hidden(data):
  w,a,s,e=data
  return first(m,w[:,:-1],a,inp(a,s,arm))
 v=[t.cat([q[:128],q[16384:16512]]) for q in stream]
 geo=geometry(hidden(v),probe.weight)
 b=[t.cat([q[128:256],q[16512:16640]]) for q in stream]
 bag['fit'+str(j)]=((probe(hidden(b)).squeeze(-1)>0)==b[1]).float().mean().item()
 for num,panel in enumerate(panels):
  hs=t.cat([hidden(z) for z in zip(*(q.split(64) for q in panel))])
  keys,out=edit(m,probe,geo,hs,*panel[:2])
  bag['fields']=np.array(keys)
  bag[f'd{j}_{num}']=out
