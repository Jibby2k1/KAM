import torch as t,numpy as np
from fixed_set import split
from pathlib import Path
ns={}
exec(Path('measure.py').read_text().replace("device='cuda'","device='cpu'"),ns)
ns.update(fit=lambda *args:[1.0],forward=lambda model,*args:(None,model))
t.manual_seed(111)
y=t.randint(2046,(11,8))
r,d=t.randint(-5,6,(2,11,7,2046)).double()
a=ns['observe'](r,None,None,[(y,y)],None,t.zeros(2046,dtype=t.bool),(d,None,1.))[1]
f,m=split(d.numpy(),r.numpy(),y[:,1:].numpy())
np.testing.assert_allclose(a[:,16:19],np.stack([*f,m[0]]).mean(-1).T,atol=1e-11,rtol=0)
print('Paired GPU code on CPU vs NumPy with ties passed.')
