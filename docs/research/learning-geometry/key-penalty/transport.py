import torch as t, math, json
from pilot import make
from pathlib import Path
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
t.set_default_dtype(t.float64)
def setup(seed,arm,r):
 m=make(arm,seed,'cpu')
 state=[]
 for name,p in m.named_parameters():
  d=t.ones_like(p)
  if '.qkv.' in name:
   q,k,_=d.chunk(3,0)
   q.fill_(1/r);k.fill_(r)
  p.data.mul_(d)
  state.append((p,d,t.zeros_like(p),t.zeros_like(p)))
 return m,state
@t.no_grad()
def mapped(state,step,limit,fix_norm=True):
 norm=t.linalg.vector_norm(t.stack([t.linalg.vector_norm(p.grad*d if fix_norm else p.grad) for p,d,_,_ in state]))
 factor=(limit/(norm+1e-6)).clamp(max=1)
 for p,d,m,v in state:
  g=p.grad*factor
  m.lerp_(g,.1)
  v.mul_(.95).addcmul_(g,g,value=.05)
  p.mul_(1-.002*.01)
  denom=v.sqrt()/math.sqrt(1-.95**step)+1e-8/d
  p.add_(-.002*d*m/(1-.9**step)/denom)
 return float(factor)
def run(seed,f,c,limit):
 arm=lambda z:'radial' if z==1 else 'mid'
 r=math.sqrt(f/c)
 tracks=[setup(seed,arm(f),1),setup(seed,arm(f),1)]+[setup(seed,arm(c),r) for _ in range(3)]
 opts=[t.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False) for m,_ in tracks]
 x=t.randint(0,2046,(17,4,33),generator=t.Generator().manual_seed(101*seed))
 errs=[];clips=0
 for step,a in enumerate(x,1):
  z=[]
  for j,(m,state) in enumerate(tracks):
   m.zero_grad(set_to_none=True)
   y=m(a[:,:-1])[0]
   z.append(y.detach())
   if step==17:continue
   t.nn.functional.cross_entropy(y.flatten(0,1),a[:,1:].flatten()).backward()
   if j in [0,2]:
    norm=t.nn.utils.clip_grad_norm_(m.parameters(),limit)
    if j==0:clips+=int(norm>limit)
    opts[j].step()
   else:mapped(state,step,limit,j!=4)
  errs.append([float((a-z[0]).abs().max()) for a in z[1:]])
 peak=t.tensor(errs).amax(0).tolist()
 assert peak[0]<1e-9 and peak[2]<1e-9 and peak[1]>1e-4,peak
 if limit<1:
  assert clips>0 and peak[3]>1e-6
 else:assert clips==0 and peak[3]<1e-9
 print(seed,f,c,limit,clips,peak,flush=True)
 return dict(seed=seed,f=f,c=c,limit=limit,clips=clips,errors=errs)
if __name__=='__main__':
 rows=[run(seed,f,c,limit) for seed in [1,2,3] for f,c in [(.5,1),(1,.5)] for limit in [.1,1e6]]
 Path('transport.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
