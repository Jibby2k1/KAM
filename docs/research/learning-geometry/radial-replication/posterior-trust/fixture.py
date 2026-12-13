from pathlib import Path
import numpy as np
exec(Path('causal.py').read_text().split('import torch')[0])
rng=np.random.default_rng(45)
for i in range(100):
 x=rng.normal(size=(150,5));x[:,2]=rng.random(150)<i/100
 out=record(x)
 assert len(out)==28
 z=0.;last=0.;s=np.zeros(5);ws=[]
 for j,(a,u,y,cond,width) in enumerate(x):
  b=a+u-x[:j,1].mean() if j else a
  p,q=1/(1+np.exp(-np.array([a,b])))
  w,d=1/(1+np.exp(-np.array([z,last])))
  ws.append(w)
  pred=np.array([p,q,(p+q)/2,(1-w)*p+w*q,(1-d)*p+d*q])
  loss=-np.log(pred if y else 1-pred)
  s+=loss
  last,z=z,z+loss[0]-loss[1]
  if j in (16,74,103,149):
   np.testing.assert_allclose(record(x[:j+1])[9:14],s,atol=1e-10,rtol=0)
 np.testing.assert_allclose(out[14:18],[v.mean() for v in np.array_split(ws,4)],atol=1e-10,rtol=0)
print('400 prefix checks passed')
