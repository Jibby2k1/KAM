from packed import *
from scipy.optimize import brentq
import json,sys
from pathlib import Path
names=['fineweb','c4','arxiv','pubmed']
def tables(x):
 x=x.astype('int64')
 out=[]
 for k in range(3):
  y=x[:,max(k,1):].copy()
  mask=y>=0
  for i in range(1,k+1):y+=x[:,max(k,1)-i:-i]*V**i
  keys,c=np.unique(y[mask],return_counts=True)
  assert c.sum()==(x>=0).sum()-len(x)*max(k,1)
  ctx,start,types=np.unique(keys//V,return_index=True,return_counts=True)
  out.append((keys,c,ctx,types,np.add.reduceat(c,start)))
 return out
def chunk(t,x,start,letters):
 x=x.astype('int64')
 r,q=np.nonzero((np.arange(x.shape[1])>=start[:,None])&(x>=0))
 q-=1
 a,b,y=x[r,q-1],x[r,q],x[r,q+1]
 i,j=np.nonzero((x[r]==b[:,None])&(np.arange(x.shape[1])<q[:,None]))
 d=np.ones_like(i)
 for k in range(1,4):
  d+=((d==k)&(j>=k)&(x[r[i],q[i]-k]==x[r[i],np.maximum(j-k,0)]))
 z=np.zeros(len(q),int);np.maximum.at(z,i,d)
 win=d==z[i]
 def agg(w):return np.bincount(i,weights=w,minlength=len(q))
 w=.5/agg(np.ones_like(i))[i]+.5*win/agg(win)[i]
 v=x[r[i],j+1]
 assert np.max(abs(agg(w)-(z>0)))<1e-10
 return np.column_stack([probability(t,a,b,y),agg(w*(v==y[i])),z,agg(w*probability(t[:1],a[i],b[i],v)),agg(w*probability(t,a[i],b[i],v)),~(letters[a]|letters[b])])
def data(t,x,s,letters):
 return np.vstack([chunk(t,x[j:j+128],s[j:j+128],letters) for j in range(0,len(x),128)])
def opt(a):
 d=a[:,1]/a[:,0]-1
 def f(u):return np.mean(d/(1+u*d))
 return 0. if f(0)<=0 else .999999 if f(.999999)>=0 else brentq(f,0,.999999)
def train(k,x,s,letters):
 l,r=np.random.default_rng(77112).permutation(len(x)).reshape(2,-1)
 a=np.vstack([data(tables(x[u]),x[v],s[v],letters) for u,v in [(l,r),(r,l)]])
 out={}
 for d in range(1,5):
  b=a[a[:,2]==d]
  row=dict(A=opt(b))
  for i,n in enumerate('UB',3):
   cuts=np.unique(np.quantile(b[:,i],[.25,.5,.75]))
   pos=np.searchsorted(cuts,b[:,i])
   sizes=np.bincount(pos,minlength=len(cuts)+1)
   assert min(sizes)>0
   row[n]=dict(cuts=cuts.tolist(),weights=[opt(b[pos==c]) for c in range(len(sizes))],n=sizes.tolist())
  out[str(d)]=row
 Path(k+'-mass.json').write_text(json.dumps(out,indent=2))
 if k=='W':
  ref=json.load(open('../xprior-overlap-v1/weights.json'))
  for d,row in out.items():
   assert abs(row['A']-ref[d]['A'])<1e-9
   for n in 'UB':np.testing.assert_allclose(row[n]['weights'],ref[d][n]['weights'],atol=1e-8)
 print(k,'trained',flush=True)
def vocab(k):
 tok=json.load(open('word.json' if k=='W' else 'stream.json'))['model']['vocab']
 letters=np.zeros(V,bool)
 for u,i in tok.items():
  if i>=2:letters[i-2]=any(bytes([ord(c)-256]).isalnum() for c in u)
 return letters
if __name__=='__main__':
 k=sys.argv[1];f=np.load(k+'fit.npz')
 train(k,f['x'],f['start'],vocab(k))
