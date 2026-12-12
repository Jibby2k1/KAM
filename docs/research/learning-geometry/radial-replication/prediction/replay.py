import sys, torch as t, numpy as np
import scale
from geometry import decompose
targets={256:'early',384:'early',768:'late',896:'late'}
@t.no_grad()
def paired(clean,changed,held):
 output=[]
 for w in held.split(32):
  p,q=[m(w[:,:-1])[0] for m in (clean,changed)]
  assert p.shape==q.shape==(32,150,2046)
  a=decompose(p,q,w[:,1:])
  d,k,l,f,b=a.unbind(-1)
  err=(d-k-l).abs()
  assert err.max()<1e-10 and k.min()>-1e-10 and ((k-f).abs()-b).max()<1e-10
  output.append(t.stack([d.mean(1),k.mean(1),l.mean(1),f.mean(1),(k-f).abs().mean(1),err.amax(1)],1))
 return t.cat(output).cpu().numpy()
def replay(seed,cell):
 states={};order=np.roll(np.arange(6),seed%6)
 original=scale.evaluate
 calls=0
 def evaluate(m,held):
  nonlocal calls
  i=order[calls//7];step=scale.checks[1+calls%7];calls+=1
  mode=scale.arms[i%3]
  if step in targets and mode in ('radial',targets[step]):
   states[i//3,mode,step]={k:v.detach().clone() for k,v in m.state_dict().items()}
  return original(m,held)
 scale.evaluate=evaluate
 try:scale.train(seed,cell)
 finally:scale.evaluate=original
 assert calls==42 and len(states)==16
 path=f'pair{cell}_{seed}.npz'
 with np.load(path) as r:
  bag={a:r[a] for a in r.files if a in [m+o for m in scale.arms for o in '01']}
 held=t.as_tensor(np.load(['news','med'][cell]+'fresh.npy'),device='cuda',dtype=t.long)
 clean,changed=[scale.make(192,'radial',seed,'cuda') for _ in range(2)]
 for o in range(2):
  for step,mode in targets.items():
   clean.load_state_dict(states[o,'radial',step]);changed.load_state_dict(states[o,mode,step])
   z=paired(clean,changed,held)
   j=scale.checks.index(step)-1
   diff=bag[mode+str(o)][j]-bag['radial'+str(o)][j]
   assert np.isfinite(z).all() and np.max(abs(z[:,0]-diff))<1e-7
   bag[f'p{o}_{step}']=z
 np.savez_compressed(path,**bag)
if __name__=='__main__':replay(int(sys.argv[1]),int(sys.argv[2]))
