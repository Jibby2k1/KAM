from fit import *
from scipy.optimize import minimize_scalar
train,dev,*panels=load()
w=np.array(json.load(open('selection.json')))
probs=predict(train,dev)
for a,q in zip(w[1:],probs[1:]):
 def loss(v):return float(-np.log((1-v)*probs[0]+v*q).mean())
 opt=minimize_scalar(loss,method='bounded',bounds=(0,1),options={'xatol':1e-10})
 assert abs(a-opt.x)<1e-5 and loss(a)<=opt.fun+1e-11
print('Independent development minimization passed')
rng=np.random.default_rng(45075)
data={}
with open('scores.csv','w') as f,open('comparisons.csv','w') as g:
 z=csv.writer(f);s=csv.writer(g);z.writerow('panel windows targets model weight nll ppl'.split());s.writerow('panel control gain lo hi'.split())
 for src,x in zip(['BillSum','C4'],panels):
  p=predict(train,x)
  m=p[0]+w[:,None]*(p-p[0])
  np.testing.assert_allclose((1-w[:,None])*p[0]+w[:,None]*p,m,rtol=1e-12)
  L=-np.log(np.vstack([m,p[2]])).reshape(5,len(x),-1).mean(-1)
  data[src]=L
  for label,v,y in zip(['P','H','Q','D','Q_full'],[*w,1],L):
   z.writerow([src,len(x),len(x)*142,label,v,y.mean(),np.exp(y.mean())])
  d=L[[0,1,3]]-L[2]
  means=np.vstack([d[:,rng.integers(0,len(x),size=(500,len(x)))].mean(-1).T for i in range(100)])
  for label,v,ci in zip(['P','H','D'],d,np.quantile(means,[.025/6,1-.025/6],axis=0).T):
   s.writerow([src,label,v.mean(),*ci])
np.savez_compressed('doc-loss.npz',**data)
