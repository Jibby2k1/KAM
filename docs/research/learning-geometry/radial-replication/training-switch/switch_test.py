"""Exercise production backward against the two original policies at the exact switch."""
from pathlib import Path
import torch as t
import run
t.set_num_threads(1)
def reference(study):
 ns=vars(run).copy()
 s=Path('../xpiece'+study+'-v1/run.py').read_text()
 exec(s[s.index('def backward'):s.index('def trainone')],ns)
 return ns['backward']
oo,dd=reference('countmix'),reference('responsibility')
for arch in ['dot','radial']:
 t.manual_seed(50411)
 m=run.make(192,arch,50411,'cpu')
 run.install(m,'cc')
 for b in m.body[:2]:b.future.logical_or_(t.ones_like(b.future).tril(-3))
 m.flag=t.nn.Parameter(t.zeros(192))
 p=t.nn.Linear(192,1)
 w=t.randint(2046,(5,151))
 a=t.rand(5,150)>.5
 data=[w,a,a,a,a,a,-t.rand(5,150,dtype=t.double)*10]
 def check(fn,x,arm,j):
  m.zero_grad(set_to_none=True)
  p.zero_grad(set_to_none=True)
  row=fn(m,p,x,arm,j)
  return [row]+[q.grad for q in [*m.parameters(),*p.parameters()] if q.grad is not None]
 for j in [0,31,32,4095]:
  for name in ['direct','rolled']:
   D=(j in [0,31])==(name=='direct')
   target=check(dd,data,'direct',j) if D else check(oo,data[:-1],'L',j)
   actual=check(run.backward,data,name,j)
   assert len(actual)==len(target)>5
   for u,v in zip(actual,target):assert t.equal(u,v)
print('Exact logs and all parameter gradients agree with original rules at 0, 31, 32 and 4095 for both schedules and scorers.')
