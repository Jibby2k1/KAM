import numpy as np,csv,sys,os
from scipy.special import expit,logit
from scipy.optimize import minimize
from pathlib import Path
def get(d):
 x=d[:,:194].copy();x[:,0]=np.log1p(x[:,0])
 return x,d[:,200:319].sum(1)
def gain(z,g):
 return np.logaddexp(0,z+g)-np.logaddexp(0,z)
def constant(g):
 lo,hi=expit(-12),expit(12)
 for _ in range(55):
  p=(lo+hi)/2
  if (expit(logit(p)+g)-p).mean()>0:lo=p
  else:hi=p
 return float(np.clip(logit((lo+hi)/2),-12,12))
def cost(w,x,g,l):
 z=w[0]+x@w[1:]
 r=expit(z)-expit(z+g)
 return -gain(z,g).mean()+l/2*(w[1:]@w[1:]),np.r_[r.mean(),x.T@r/len(r)+l*w[1:]]
def fit(x,g,l,init):
 best=None
 for z in (init,0.):
  res=minimize(cost,np.r_[z,np.zeros(x.shape[1])],args=(x,g,l),method='L-BFGS-B',jac=True,bounds=[(-12,12)]+[(None,None)]*x.shape[1],options=dict(ftol=1e-13,gtol=1e-8,maxiter=1200,maxls=50))
  assert np.isfinite(res.fun)
  grad=res.jac.copy()
  grad[0]=res.x[0]-np.clip(res.x[0]-grad[0],-12,12)
  assert np.max(abs(grad))<1e-4,(l,res.message,grad.max())
  if best is None or res.fun<best[0]:best=(res.fun,res.x,max(abs(grad)))
 return best
def learn(name):
 with np.load('receipts/'+name) as f:panels=[f[f'prefix{i}'] for i in range(5)]
 train,val=zip(*(np.split(d,[3*len(d)//4]) for d in panels))
 x,g=get(np.vstack(train));v,h=get(np.vstack(val))
 m=x.mean(0);s=x.std(0).clip(.01)
 x=((x-m)/s).clip(-6,6);v=((v-m)/s).clip(-6,6)
 z=constant(g)
 bag=dict(mean=m,scale=s,K=np.array([z]))
 rows=[]
 for a,n in [('N',1),('E',2),('H',194),('S',194)]:
  u=x[:,:n].copy()
  if a=='S':
   for group in np.split(u,np.cumsum(list(map(len,train)))[:-1]):group[:,2:]=np.roll(group[:,2:],1,axis=0)
  opts=[]
  for l in [1.,.1,.01,.001,None]:
   if l is not None:_,w,grad=fit(u,g,l,z)
   else:w=np.r_[z,np.zeros(n)];grad=0.
   dev=gain(w[0]+v[:,:n]@w[1:],h).mean()
   opts.append((dev,w,l,grad))
  pick=max(range(len(opts)),key=lambda i:opts[i][0])
  bag[a]=opts[pick][1]
  for j,(dev,w,l,grad) in enumerate(opts):
   rows.append([name,a,l if l else 'constant',dev,grad,j==pick,w[0],np.linalg.norm(w[1:])])
 np.savez('selected/'+name,**bag)
 return rows
if __name__=='__main__':
 os.makedirs('selected',exist_ok=True)
 with open('selection.csv','w',newline='') as f:
  writer=csv.writer(f,lineterminator='\n')
  writer.writerow('fit arm penalty validation_gain_nats gradient selected intercept slope_norm'.split())
  for path in sorted(Path('receipts').glob('*-C.npz')):
   writer.writerows(learn(path.name));print(path.name,flush=True)
 assert len(list(Path('selected').glob('*.npz')))==18
