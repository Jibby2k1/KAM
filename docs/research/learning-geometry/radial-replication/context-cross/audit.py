"""Independent endpoint and reach verification, including exhaustive resampling."""
import csv,itertools,math
from replay import *
gate()
r=Path("receipts")
def table(name):return list(csv.DictReader(open(name+'.csv')))
tests=table("tests")
def weights(n):
 a=np.array([np.bincount(x,minlength=n) for x in itertools.combinations_with_replacement(range(n),n)])
 b=np.array([math.factorial(n)//math.prod(math.factorial(i) for i in row) for row in a])
 assert b.sum()==n**n
 return a,b
u,mu=weights(6)
v,mv=weights(4)
w=np.outer(mu,mv).ravel()
rng=np.random.default_rng(49443)
s=rng.integers(6,size=(200000,6))
o=rng.integers(4,size=(200000,4))
g=np.empty((2,2,2,6,4))
checks=[]
for i in range(24):
 with read(r/names(i)[-1]) as d:
  a=d['audit'].reshape(7,4,8)
  checks.append(a)
 for j,prefix in enumerate(['','l']):
  diff=0
  for arch in ['dot','radial']:
   with read(r/f'{prefix}{arch}-{49201+i%6}-{i//6}-L.npz') as d:
    diff=diff+(1 if arch=='dot' else -1)*d['score2048'][:,[1,3]]
  g[j,:,:,i%6,i//6]=np.stack([diff[:1024].mean(0),.5*(diff[1024:1281].mean(0)+diff[1281:].mean(0))])
checks=np.stack(checks)
assert checks[...,:4].shape==(24,7,4,4)
print('Max local change',checks[:,3:].max(),'min full response',checks[:,:3].min())
results=[]
for j,(contrast,data) in enumerate(zip(['local','interaction'],[g[1],g[0]-g[1]])):
 for h,panel in enumerate(['grants','meetings']):
  for k,metric in enumerate(['cal','logrank']):
   x=data[h,k]
   rec=next(row for row in tests if row['panel']==panel and row['metric']==metric and row['contrast']==contrast)
   q=np.quantile(x[s[:,:,None],o[:,None,:]].mean((1,2)),[.025/8,1-.025/8])
   np.testing.assert_allclose([x.mean(),*q],[float(rec[f]) for f in ['estimate','lo','hi']],atol=1e-11,rtol=0)
   vals=(u@x@v.T/24).ravel()
   ix=np.argsort(vals)
   z=vals[ix][np.searchsorted(w[ix].cumsum(),w.sum()*np.array([.025/8,1-.025/8]))]
   results.append(dict(contrast=contrast,panel=panel,metric=metric,lo=z[0],hi=z[1],sign_agreement=(np.sign(z)==np.sign(q)).all()))
with open('exact.csv','w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
print('Eight estimates and 16 interval endpoints reproduced. Enumerated',len(w),'multiplicity patterns.')
