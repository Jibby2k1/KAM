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
def inspect(m,p,arm,stream,panels,first,inp,bag,j):
 def hidden(v):return first(m,v[0][:,:-1],v[1],inp(v[1],v[2],arm))
 v=[t.cat([q[:128],q[16384:16512]]) for q in stream]
 mu,L,_,s=geometry(hidden(v),p.weight)
 u=(L.T@p.weight.flatten().double()/s).cpu().numpy()
 mu,L=mu.cpu(),L.cpu()
 model=copy.deepcopy(m).cpu().double().requires_grad_(False)
 fields=["c","marker","fd","erase_kl","remove","accuracy_change"]+[k+t for k in ("pair","strict") for t in ("_lo","_f","_hi","_f1","_f2","_kl1","_kl2","_loss1","_loss2","_acc1","_acc2")]
 bag["fields"]=np.array(fields)
 for index,panel in enumerate(panels):
  out=[]
  hs=t.cat([hidden(z) for z in zip(*(q.split(64) for q in panel))])[::16,:96].cpu().double()
  ref=model.vocab(model.body[2](model.body[1](hs)[:,-1]))
  for ix,(h,log) in enumerate(zip(hs,ref)):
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
   selected=[match(G,u,z,strict) for strict in (False,True)]
   assert all(q is not None for q in selected)
   y=int(panel[0][ix*16,96])
   def eval_edit(d):
    new=call(x-c*(L@t.from_numpy(d))).log_softmax(0)
    return (prob@(lp-new)).item(),(lp[y]-new[y]).item(),int(new.argmax()==y)-int(lp.argmax()==y)
   row=[c,int(panel[1][ix*16,95]),fd,*eval_edit(u)]
   for lo,f,hi,obs,d in selected:
    edits=[eval_edit(r) for r in d]
    row.extend([lo,f,hi,*obs,*np.array(edits).T.flatten()])
   out.append(row)
  values=np.array(out)
  assert np.isfinite(values).all() and values.shape==(len(hs),len(fields))
  bag['site'+str(index)]=values
