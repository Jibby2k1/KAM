import sys
from gradient import *
from train import make
from decoder import digest
from pathlib import Path
t.set_num_threads(1);t.use_deterministic_algorithms(True);t.backends.cuda.matmul.allow_tf32=False
def build(W,h,y):
 x=h.flatten(0,1);z=x@W.T;p=z.softmax(1)
 F=gradient(x,y.flatten(),p)
 Y=t.nn.functional.one_hot(y,len(W)).double().mean(0)
 U=(Y-p.reshape(len(h),8,-1)).flatten(0,1).T@x/len(x)
 B=t.zeros_like(U);B[:,-1]=U[:,-1]
 C=-W.clone();C[:,-1]+=z.mean(0)
 assert (x@C.T).mean(0).abs().max()<1e-10
 return unit(t.stack([F,U,-W,B,C]))
def gram(basis,x,p):
 v=x@basis.transpose(1,2)
 a=v-(v*p).sum(2,keepdim=True)
 return (a*p).flatten(1)@a.flatten(1).T/len(x)
def directions(A,G):
 # Coordinates with respect to the five input directions.
 I=t.eye(5,dtype=A.dtype,device=A.device)
 l=[*I]
 for ix in [[2],[3],[4],[2,3,4]]:
  V=I[ix]
  coeff=t.linalg.solve(V@G@V.T,V@G[:,1])
  proj=coeff@V
  res=I[1]-proj
  assert ((V@G@res).abs()/(G.diag()[ix]*(res@G@res)).sqrt()).max()<1e-8
  l.append(res)
 l.append(proj)
 D=t.stack(l)
 return D,(D@A.flatten(1)).reshape(-1,*A.shape[1:])
def kl(v,p):
 return ((p*t.expm1(v)).sum(-1).log1p()-(v*p).sum(-1)).mean(1)
def steps(W,A,x):
 p=(x@W.T).softmax(1)
 G=gram(A,x,p)
 vals=[];stats=[]
 for i,M in enumerate([A.flatten(1)@A.flatten(1).T,G]):
  D,dirs=directions(A,M)
  v=x@dirs.transpose(1,2)
  norm=dirs.norm(dim=(1,2))
  fisher=(D@G@D.T).diag()/2
  assert fisher.min()>0
  scale=.01/norm if not i else (1e-6/fisher).sqrt()
  if i:
   for _ in range(6):scale=scale*(1e-6/kl(v*scale[:,None,None],p)).sqrt()
  actual=kl(v*scale[:,None,None],p)
  if i:assert (actual-1e-6).abs().max()<1e-10
  assert t.isfinite(scale).all() and scale.min()>0
  vals.append(dirs*scale[:,None,None])
  stats.append(t.stack([scale,norm*scale,fisher*scale**2,actual,(D@M@D.T).diag()/M[1,1]],1))
 return t.stack(vals),t.stack(stats),G
def measure(W,x,y,rare,dirs):
 z=x@W.T;p=z.softmax(1);base=z.logsumexp(1)
 alt=y.roll(8)
 out=[]
 def group(l):
  return t.where(rare[y],l.masked_fill(~rare,-t.inf).logsumexp(-1),l.masked_fill(rare,-t.inf).logsumexp(-1))
 g=group(z)
 for d in dirs.split(4):
  v=x@d.transpose(1,2)
  def pick(k):return v.gather(2,k[None,:,None].expand(len(v),-1,1)).squeeze(-1)
  pos=pick(y)
  b=(z+v).logsumexp(2)-base
  forward=pos-b
  reverse=-pos-((z-v).logsumexp(2)-base)
  cost=b-(p*v).sum(-1)
  assert cost.min()>-1e-10
  groupgain=group(z+v)-g-b
  out.append(t.stack([forward,reverse,cost,groupgain,forward-groupgain,pos-pick(alt)],-1))
 return t.cat(out)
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
  trial=[]
  for w in data:
   h,y=states(m,w[j*128:(j+1)*128],flags)
   cal,_=states(m,w[256+j*128:384+j*128],flags)
   trial.append(steps(W,build(W,h,y),cal.flatten(0,1)))
  dirs,stats,grams=[t.stack(v) for v in zip(*trial)]
  bag['stats'+str(j)]=stats.cpu().numpy();bag['gram'+str(j)]=grams.cpu().numpy()
  vals=[]
  for w in data:
   h,y=states(m,w[len(w)-(j+1)*256:len(w)-j*256],flags)
   v=measure(W,h.flatten(0,1),y.flatten(),rare,dirs.flatten(0,2))
   vals.append(v.reshape(5,2,10,8,256,6).mean(4))
  bag['data'+str(j)]=t.stack(vals).cpu().numpy()
  with np.load('../xpiecegradparts-v1/'+name) as prev:
   for k,l in [(0,0),(1,2)]:np.testing.assert_allclose(bag['data'+str(j)][:,:,0,k,:,:2],prev['data'+str(j)][:,:,l,:,:2],rtol=0,atol=1e-10)
 with open(name,'xb') as f:np.savez_compressed(f,**bag)
 print(name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
