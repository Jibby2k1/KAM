import torch as t,numpy as np
from calibration import forward
def load(device):
 f=np.load('freq.npy')
 b=t.tensor(np.digitize(f,[1,10,100,1000]),device=device)
 flags=t.tensor(np.load('flags.npy'),device=device)
 assert f.sum()==4915200 and np.array_equal(np.load('single.npy'),flags[:,2].cpu().numpy())
 return b,flags,[t.where(b==i)[0] for i in range(5)]
def sums(z,ix):
 return t.stack([t.logsumexp(z.index_select(-1,i),-1) for i in ix],-1)
def binary(s):
 return t.stack([s[:,:,2:].logsumexp(-1),s[:,:,:2].logsumexp(-1)],-1)
def fit(z,y):
 target=y.double().mean()
 mass=lambda v:(z+v).sigmoid().mean()
 lo,hi=-10.,10.
 for _ in range(40):
  mid=(lo+hi)/2
  if mass(mid)<target:lo=mid
  else:hi=mid
 v=(lo+hi)/2
 return np.array([v,target.item(),mass(0).item(),mass(v).item()])
def block(z,y,a,info):
 b,flags,ix=info
 group=b[y];r=group<2
 s=sums(z,ix)
 take=lambda v,i:v.gather(-1,i.unsqueeze(-1)).squeeze(-1)
 denom=s.logsumexp(-1)
 event=take(s,group)
 pair=binary(s)
 binary_mass=take(pair,r.long())
 gold=take(z,y)
 mean=z.mean(-1)
 h=t.stack([t.ones_like(mean),denom-gold,denom-event,event-gold,denom-binary_mass,binary_mass-gold,
            z.argmax(-1)==y,((z-mean[...,None])**2).mean(-1).sqrt(),gold-mean,z.amax(-1)-gold,(pair[:,:,1]-denom).exp()],-1)
 g=t.stack([t.ones_like(a),*[group==k for k in range(5)],*flags[y].unbind(-1),a,r],-1)
 return g.reshape(-1,4800,11).double().transpose(1,2)@h.reshape(-1,4800,11)
@t.no_grad()
def measure(m,probe,panels,dev,beta,bag,j):
 info=load(dev[0].device);b,flags,ix=info
 vals=[]
 for w,a in zip(*(k.split(64) for k in dev)):
  u=binary(sums((forward(m,probe,w,a)[1]*beta).double(),ix))
  vals.append(u[:,:,1]-u[:,:,0])
 diag=fit(t.cat(vals),b[dev[0][:,1:]]<2)
 bag[f'bias{j}']=diag
 for i,(words,marks) in enumerate(panels):
  out=[]
  for w,a in zip(words.split(64),marks.split(64)):
   z=forward(m,probe,w,a)[1]
   scaled=(z*beta).double()
   out.append(t.stack([block(q,w[:,1:],a,info) for q in [z.double(),scaled,scaled+(b<2).double()*float(diag[0])]],1))
  val=t.cat(out).cpu().numpy()
  for k,name in enumerate(['eval','cal']):
   np.testing.assert_allclose(val[:,k,0,1]/4800,bag[f'{name}{j}_{i}'][:,0]/4800,rtol=0,atol=1e-6)
  np.testing.assert_allclose(val[:,1,:,5],val[:,2,:,5],atol=1e-7,rtol=0)
  assert np.isfinite(val).all()
  bag[f'freq{j}_{i}']=val
