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
g=np.empty((4,2,2,6,4))
labels=['ldot-gdot','ldot-gradial','sdot-gdot','sradial-gradial']
for i in range(24):
 with_files=names(i)
 for j,(a,b) in enumerate([(0,2),(0,3),(4,2),(5,3)]):
  with read(r/with_files[a]) as x,read(r/with_files[b]) as y:
   d=(x['score2048']-y['score2048'])[:,[1,3]]
   g[j,:,:,i%6,i//6]=np.stack([d[:1024].mean(0),.5*(d[1024:1281].mean(0)+d[1281:].mean(0))])
results=[]
for j,(contrast,data) in enumerate(zip(labels,g)):
 for h,panel in enumerate(['grants','meetings']):
  for k,metric in enumerate(['cal','logrank']):
   x=data[h,k]
   rec=next(row for row in tests if row['panel']==panel and row['metric']==metric and row['contrast']==contrast)
   q=np.quantile(x[s[:,:,None],o[:,None,:]].mean((1,2)),[.025/16,1-.025/16])
   np.testing.assert_allclose([x.mean(),*q],[float(rec[f]) for f in ['estimate','lo','hi']],atol=1e-11,rtol=0)
   vals=(u@x@v.T/24).ravel()
   ix=np.argsort(vals)
   z=vals[ix][np.searchsorted(w[ix].cumsum(),w.sum()*np.array([.025/16,1-.025/16]))]
   results.append(dict(contrast=contrast,panel=panel,metric=metric,lo=z[0],hi=z[1],sign_agreement=(np.sign(z)==np.sign(q)).all()))
with open('exact.csv','w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
print('Sixteen estimates and 32 interval endpoints reproduced. Enumerated',len(w),'multiplicity patterns.')
