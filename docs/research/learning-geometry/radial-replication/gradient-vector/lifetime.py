from train import *
import weakref,gc
from types import SimpleNamespace
gc.disable()
def check():
 ob=SimpleNamespace(swap_mode='I')
 q,k=t.randn(2,2,3,11,64,requires_grad=True).unbind(0)
 refs=[weakref.ref(k),weakref.ref(q)]
 z=score(q,k,'radial',False,ob)
 z.sum().backward()
 return refs
print('retained graph tensors',sum(v() is not None for _ in range(10) for v in check()))
