import numpy as np,csv,hashlib
from pathlib import Path
V=2046
srcs=['XSum','arXiv','C4']
def load(s):
 p=Path('../xradial-scale-v1')/(s+'fit.npy')
 assert hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name in Path('shared.sha256').read_text()
 return np.load(p).astype('int64')
w=np.vstack([load(k) for k in ['news','med']])
u=np.bincount(w[:,1:].ravel(),minlength=V)+.5
u=u/u.sum()
def lookup(ids,freq,key):
 i=np.minimum(ids.searchsorted(key),len(ids)-1)
 return freq[i]*(ids[i]==key)
def train(keys,y):
 z,f=np.unique(keys*V+y,return_counts=True)
 k,t=np.unique(z//V,return_counts=True)
 n=np.add.reduceat(f,np.r_[0,t.cumsum()[:-1]])
 assert n.sum()==y.size
 def prob(q,target,lower):
  F=lookup(z,f,q*V+target)
  N=lookup(k,n,q)
  T=lookup(k,t,q)
  return np.where(N,(F+T*lower)/np.maximum(1,N+T),lower)
 return prob
one=train(w[:,:-1],w[:,1:])
two=train(w[:,:-2]*V+w[:,1:-1],w[:,2:])
rng=np.random.default_rng(48417)
sw=rng.multinomial(9,[1/9]*9,60000)/9
out=[]
for s in srcs:
 x=np.load(s.lower()+'.npy').astype('int64')
 y=x[:,1:];p=one(x[:,:-1],y,u[y])
 p[:,1:]=two(x[:,:-2]*V+x[:,1:-1],y[:,1:],p[:,1:])
 assert (p>0).all() and (p<=1).all()
 for i,j in [(0,0),(13,1),(59,4),(99,149),(1000,65)]:
  def wb(v,lower):
   if not v.size:return lower
   h=np.bincount(v,minlength=V);t=(h>0).sum()
   return (h+t*lower)/(h.sum()+t)
  r=wb(w[:,1:][w[:,:-1]==x[i,j]],u)
  if j:r=wb(w[:,2:][(w[:,:-2]==x[i,j-1])&(w[:,1:-1]==x[i,j])],r)
  np.testing.assert_allclose(r.sum(),1)
  np.testing.assert_allclose(p[i,j],r[y[i,j]],atol=1e-14,rtol=0)
 nll=-np.log(p).reshape(48,4800).mean(1)
 bs=rng.multinomial(48,[1/48]*48,60000)/48
 for m in ['dot','radial']:
  v=np.stack([np.load(f'receipts/{m}-{seed}-L.npz')[f'p2048_{srcs.index(s)}'][:,0]/4800 for seed in range(46101,46110)])
  d=nll-v
  lo,hi=np.quantile(((sw@d)*bs).sum(1),[.025/6,1-.025/6])
  out.append(dict(source=s,model=m,count_loss=nll.mean(),count_ppl=np.exp(nll.mean()),count_bpb=nll.mean()*y.size/np.load(s.lower()+'bytes.npy').sum()/np.log(2),model_loss=v.mean(),model_ppl=np.exp(v.mean()),saving=d.mean(),lo=lo,hi=hi,wins=int((d.mean(1)>0).sum())))
  print(s,m,*[round(float(z),4) for z in list(out[-1].values())[2:]])
with open('counts.csv','w',newline='') as f:
 c=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n');c.writeheader();c.writerows(out)
