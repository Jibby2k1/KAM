import torch as t,numpy as np
from train import make
from context import evaluate
from prior import Prior,build
t.set_num_threads(1)
models=[]
for i,arch in enumerate(['dot','dot','radial','dot','radial']):
 m=make(192,arch,i,'cpu')
 m.flag=t.nn.Parameter(t.randn(192))
 if i>=3:
  from context import restrict
  restrict(m)
 models.append((m,t.nn.Linear(192,1),1.))
flags=t.randint(2,(2046,2)).bool()
w=t.randint(2046,(8,151))
from masks import masks
p=(w,masks(w[:,:-1],flags))
result=evaluate(models,Prior([build(w.numpy(),2)],'cpu'),p,[p],flags,.3)
assert result['scores'].shape==(2,4,2,8,5)
assert np.max(result['audit'][3:])==0
assert np.min(result['audit'][:3])>0
print('Full and local perturbations, shape, recalibration and frozen mixture passed on synthetic inputs.')
