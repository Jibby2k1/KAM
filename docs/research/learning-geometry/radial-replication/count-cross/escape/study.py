import sys,numpy as np,csv,hashlib
from pathlib import Path
sys.path.insert(0,'../xpieceresid-v1')
from independent import context_reference
def load(f):
 p=Path(f)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]
 return np.load(p).astype('int64')
hashes={s.split()[1]:s.split()[0] for s in Path('../xpiecesmooth-v1/RUN.sha256').read_text().splitlines()}
V=2046
fit=np.vstack([load('../xradial-scale-v1/'+s+'fit.npy') for s in ('news','med')])
names=['wire','reviews','xsum','arxiv','c4']
panels=[load(('../xpiecegenres-v1/' if j<2 else '../xpieceoutside-v1/')+s+'.npy') for j,s in enumerate(names)]
x=np.vstack(panels)
ref=context_reference(fit,x)
base=np.bincount(fit[:,1:].ravel(),minlength=V)+.5
q=np.tile((base/base.sum())[x[:,1:]],(4,1,1))
records=[]
for depth in (1,2):
 def xy(w):
  k=w[:,:-1] if depth==1 else w[:,:-2]*V+w[:,1:-1]
  return k,w[:,depth:]
 ctx,y=xy(fit);key,count=np.unique(ctx*V+y,return_counts=True)
 n=np.bincount(key//V,weights=count,minlength=V**depth)
 t=np.bincount(key//V,minlength=V**depth)
 k,v=xy(x)
 pos=key.searchsorted(k*V+v).clip(max=len(key)-1)
 hits=np.where(key[pos]==k*V+v,count[pos],0)
 labels=np.full(x[:,1:].shape,3)
 labels[:,depth-1:]=np.where(n[k]==0,2,(hits==0).astype(int))
 records.append(labels)
 for i,r in enumerate([1,2,1,2] if depth==1 else [1,1,2,2]):
  z=q[i,:,depth-1:]
  u=np.maximum(r*t[k],1)
  z[:]=(hits+u*z)/(n[k]+u)
assert (q>0).all()
loss=-np.log(q)
np.testing.assert_allclose(loss[[0,3]],ref,rtol=0,atol=2e-14)
rng=np.random.default_rng(48602)
tests=[];parts=[];scores=[];offset=0
for s,w in zip(names,panels):
 sl=slice(offset,offset+len(w));offset+=len(w)
 a,b,c,d=loss[:,sl]
 archive='../xpiecegenres-v1' if s in names[:2] else '../xpieceresid-v1'
 rows={r['arm']:float(r['nll']) for r in csv.DictReader(open(archive+'/scores.csv')) if r['model']=='dot' and r['source'].lower()==s}
 np.testing.assert_allclose([a.mean(),d.mean()],[rows['C'],rows['A']],rtol=0,atol=1e-6)
 u=.5*(a-b+c-d);v=.5*(a-c+b-d)
 np.testing.assert_allclose(u+v,a-d,atol=1e-14)
 scores.append(dict(source=s,targets=a.size,**{k:np.exp(z.mean()) for k,z in zip(['standard','one','two','both'],[a,b,c,d])}))
 n=len(w)//32
 draws=rng.multinomial(n,[1/n]*n,100000)/n
 for name,z in [('one',u),('two',v),('total',a-d),('one_minus_two',u-v)]:
  means=z.reshape(n,-1).mean(1)
  lo,hi=np.quantile(draws@means,[.025/20,1-.025/20])
  tests.append(dict(source=s,test=name,saving=z.mean(),lo=lo,hi=hi,passed=bool(lo>0)))
 for depth,z in enumerate([u,v]):
  for j,k in enumerate(['seen','unseen','absent','first']):
   h=z[records[depth][sl]==j]
   if h.size:parts.append(dict(source=s,depth=depth+1,group=k,targets=h.size,conditional=h.mean(),contribution=h.sum()/z.size))
 print(s,round(u.mean(),5),round(v.mean(),5),round((a-d).mean(),5))
for name in ['tests','parts','scores']:
 data=globals()[name]
 with open(name+'.csv','w',newline='') as f:
  out=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');out.writeheader();out.writerows(data)
print('Verified 998400 positions at both endpoints against sorted lookup and all ten archived source means.')
