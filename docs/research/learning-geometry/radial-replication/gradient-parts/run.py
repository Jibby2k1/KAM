import sys
from gradient import *
from train import make
from decoder import digest
from pathlib import Path
t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
@t.no_grad()
def run(seed,arch):
 name=f'{arch}-{seed}-C.npz'
 src=Path('../xpieceprefixtrust-v1')
 m=make(192,arch,seed,'cuda')
 m.flag=t.nn.Parameter(t.zeros(192,device='cuda'))
 m.load_state_dict(t.load(src/(name+'.pt'),weights_only=True))
 with np.load(src/name) as d:
  assert digest(m.parameters())==d['trace'][-1]
  bag={'trace':d['trace']}
 W=t.cat([m.vocab.weight,m.vocab.bias[:,None]],1).double()
 with np.load('views.npz') as f:flags=t.tensor(f['table'],device='cuda')
 rare=t.tensor(np.load('freq.npy')<10,device='cuda')
 data=[t.tensor(np.load(s+'.npy'),device='cuda',dtype=t.long) for s in ['wire','reviews','xsum','arxiv','c4']]
 for j in range(2):
  dirs=[]
  for w in data:
   h,y=states(m,w[j*128:(j+1)*128],flags);x=h.flatten(0,1)
   p=(x@W.T).softmax(1)
   target=t.nn.functional.one_hot(y,2046).double()
   probs=p.reshape(128,8,-1)
   M=(target-probs).mean(0).T@h.mean(0)/8
   hc=(h-h.mean(0)).flatten(0,1)
   Y=target.flatten(0,1).T@hc/1024
   Q=p.T@hc/1024
   U=M-Q
   F=gradient(x,y.flatten(),p)
   S=gradient(x,y.roll(1,0).flatten(),p)
   t.testing.assert_close(F,U+Y,rtol=0,atol=1e-11)
   t.testing.assert_close(U,(target.mean(0).expand_as(target)-probs).flatten(0,1).T@x/1024,rtol=0,atol=1e-11)
   assert not Y[:,-1].any() and not Q[:,-1].any()
   dirs.extend([F,S,U,M,Y,-Q])
  raw=t.stack(dirs)
  norms=raw.norm(dim=(1,2)).reshape(5,6)
  bag['norm'+str(j)]=norms.cpu().numpy()
  vals=[]
  for w in data:
   h,y=states(m,w[len(w)-(j+1)*256:len(w)-j*256],flags)
   x=h.flatten(0,1)
   v,_=probe(x,y.flatten(),x@W.T,rare,unit(raw)*.01)
   vals.append(v.reshape(5,6,8,256,5).mean(3))
  bag['data'+str(j)]=t.stack(vals).cpu().numpy()
  if j==0:
   with np.load('../xpiecegradientmap-v1b/'+name) as prev:
    for k in range(2):np.testing.assert_allclose(bag['data0'][:,:,k],prev['map2048'][:,0,k*5:k*5+5],rtol=0,atol=1e-10)
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
run(int(sys.argv[1]),sys.argv[2])
