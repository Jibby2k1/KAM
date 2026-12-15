import test as m
from test import t,np,csv
original=m.fixture
def expanded(task,held):
 z,y=original(task,held)
 a=z.reshape(-1,4,3)
 return t.cat([a,a*t.tensor([1.,-1.,1.])],1).reshape(-1,3),y.reshape(-1,4).repeat(1,2).flatten()
m.fixture=expanded
import inspect
exec(inspect.getsource(m.run).replace('10,-1,4','10,-1,8'),m.__dict__)
m.state={}
with open('balanced-seeds.csv','w') as p,open('balanced.csv','w') as q:
 m.detail=csv.writer(p);m.summary=csv.writer(q)
 m.detail.writerow('task mode edit start loss accuracy strict'.split());m.summary.writerow('task mode edit loss accuracy strict successful'.split())
 for mode in 'affine additive bend product joint staged half symmetric equalExperts experts'.split():m.run('outer',mode)
np.savez('balanced.npz',**m.state)
a=np.load('weights.npz')
z,y=expanded('outer',True)
with open('swap.csv','w') as f:
 w=csv.writer(f);w.writerow(['mode','original','flipped','joint'])
 for k in a.files:
  if not k.startswith('outer_'):continue
  mode=k[6:]
  ok=(m.logits(t.tensor(a[k]),z,mode)*y>0).reshape(10,128,2,4)
  w.writerow([mode,*np.median(ok.all(3).double().mean(1).numpy(),axis=0),np.median(ok.all(3).all(2).double().mean(1).numpy())])
