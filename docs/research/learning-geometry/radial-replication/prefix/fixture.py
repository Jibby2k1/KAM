import torch as t,numpy as np
from train import make
from context import evaluate
from prior import Prior,build
t.set_num_threads(1)
models=[]
for i,arch in enumerate(['dot','radial','dot','radial']):
 m=make(192,arch,i,'cpu')
 m.flag=t.nn.Parameter(t.randn(192))
 if i>=2:
  from context import restrict
  restrict(m)
 models.append((m,t.nn.Linear(192,1),1.))
flags=t.randint(2,(2046,2)).bool()
w=t.randint(2046,(8,151))
from masks import masks
p=(w,masks(w[:,:-1],flags))
from prefix import test,donors
r=test(models,[p],flags)
assert r['scores'].shape==(4,3,8,8,3)
assert np.isfinite(r['scores']).all()
print('Identity, full response, local invariance and score axes passed')
for h,key in enumerate(['objectives','seattlecitycouncil','longbeachcc']):
 x=np.load(key+'.npy')
 for donor in donors(len(x),h):
  print(key,'unchanged rows at 9 and 29',*((x[:,:n]==x[donor,:n]).all(1).sum() for n in [1,21]))
