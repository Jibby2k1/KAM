import numpy as np,json,hashlib
from pathlib import Path
from visible import tape
labels=np.array([v for _,v in json.load(open('roster.json'))])
cats=np.unique(labels)
assert len(labels)==500 and len(cats)==15
size=tape('W','brown')['size'][:,1].reshape(-1,4).sum(1)
assert np.array_equal(size,tape('F','brown')['size'][:,1].reshape(-1,4).sum(1))
rng=np.random.default_rng(88140)
idx=rng.integers(len(size),size=(16000,len(size)))
cnt=np.bincount((idx+len(size)*np.arange(len(idx))[:,None]).ravel(),minlength=idx.size).reshape(idx.shape)
den=cnt@size
def stats(d):
 y=d.mean(0)
 delta=cnt@y/den
 omit=[float(y[labels!=c].sum()/size[labels!=c].sum()) for c in cats]
 return dict(gain=y.sum()/size.sum(),interval=np.quantile(delta,[.025/12,1-.025/12]).tolist(),seeds=(d.sum(1)/size.sum()).tolist(),omit=[min(omit),max(omit)],positiveFiles=int(sum(y>0)))
out=dict(total=int(size.sum()),panels={})
for k in 'WF':
 files=[]
 for i in range(8711,8714):
  base=Path('receipts')
  for row in (base/('transfer'+k+str(i)+'.sha256')).read_text().splitlines():
   h,p=row.split();assert hashlib.sha256((base/p).read_bytes()).hexdigest()==h
  f=np.load(base/('transfer'+k+str(i)+'.npz'))
  for key,a in np.load(base/('weights'+k+str(i)+'.npz')).items():np.testing.assert_array_equal(a,f[key])
  files.append(f)
 for q in ['dot','radial','count']:
  costs={}
  if q=='count':
   for name,a in np.load('count'+k+'.npz').items():costs[name]=a.reshape(1,-1,4).sum(2)/np.log(2)
   pairs=['raw-explicit','scalar-explicit']
  else:
   for name in ['raw','scalar','explicit','state','union','sham','joint']:
    costs[name]=np.stack([f[q+name] for f in files]).reshape(3,-1,4).sum(2)/np.log(2)
   pairs=['raw-joint','explicit-union','sham-union','scalar-explicit','explicit-state','joint-union']
  res=dict(cost={name:a.sum(1).mean()/size.sum() for name,a in costs.items()})
  for pair in pairs:
   a,b=pair.split('-')
   res[pair]=stats(costs[a]-costs[b])
  print(k,q,np.round(list(res['cost'].values()),5))
  for name in pairs[:3]:print(name,np.round([res[name]['gain'],*res[name]['interval'],min(res[name]['seeds'])],5))
  out['panels'][k+q]=res
Path('summary.json').write_text(json.dumps(out,indent=2))
