from train import *
import copy
from intervention import geometry
from spectral import match
def local(model,h):
 b=model.body[1]
 keys=b.qkv(b.norm(h[:-1])).reshape(-1,3,3,64).permute(1,2,0,3)
 def call(x):
  q,k,v=b.qkv(b.norm(x)).reshape(3,3,1,64).unbind(0)
  K=t.cat([keys[1],k],1)
  V=t.cat([keys[2],v],1)
  z=q@K.transpose(-1,-2)
  if b.arm=='radial':z=z-.5*K.square().sum(-1)[:,None,:]
  a=(z/8).softmax(-1)
  r=x+b.out((a@V).reshape(-1))
  return model.vocab(model.body[2](r+b.ff(r)))
 return call
@t.no_grad()
def measure(m,p,arm,stream,panels,first,inp):
 def hidden(v):return first(m,v[0][:,:-1],v[1],inp(v[1],v[2],arm))
 v=[t.cat([q[:128],q[16384:16512]]) for q in stream]
 mu,L,_,s=geometry(hidden(v),p.weight)
 u=(L.T@p.weight.flatten().double()/s).numpy()
 model=copy.deepcopy(m).double().requires_grad_(False)
 out=[]
 for index,panel in enumerate(panels):
  hs=t.cat([hidden(z) for z in zip(*(q.split(64) for q in panel))])[::4,:96].double()
  ref=model.vocab(model.body[2](model.body[1](hs)[:,-1]))
  for h,log in zip(hs,ref):
   x=h[-1];call=local(model,h)
   t.testing.assert_close(call(x),log,atol=1e-9,rtol=1e-9)
   J=t.func.jacfwd(call)(x)@L
   lp=log.log_softmax(0);prob=lp.exp()
   J=J-prob@J; G=(J.T@(prob[:,None]*J)).numpy()
   z=t.linalg.solve_triangular(L,(x-mu)[:,None],upper=False).flatten().numpy()
   c=z@u
   dx=L@t.from_numpy(u)
   v=(call(x+.025*dx)-call(x-.025*dx))/.05
   fd=(prob@(v-prob@v).square()).item()
   def kl(d):return (prob@(lp-call(x-c*(L@t.from_numpy(d))).log_softmax(0))).item()
   row=[fd,kl(u)]
   for strict in (False,True):
    lo,f,hi,obs,d=match(G,u,z,strict)
    row.extend([lo,f,hi,*obs,*[kl(r) for r in d]])
   out.append(row)
 return np.array(out).reshape(2,64,-1)
