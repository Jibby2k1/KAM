from causal import *
from train import make
from calibration import forward
from transfer import masks
from pathlib import Path
rng=np.random.default_rng(4017)
t.set_num_threads(1)
for n in [1,2,3,150,512,1024]:
 u=rng.normal(size=n)
 q=residuals(u)
 np.testing.assert_allclose(q[:,2],[v-u[:j].mean() if j else 0 for j,v in enumerate(u)],atol=1e-12)
 np.testing.assert_allclose(q[:,2:],residuals(u+5)[:,2:],atol=1e-12)
 for k in [1,n//2+1,n]:
  np.testing.assert_array_equal(residuals(u[:k])[:,:4],q[:k,:4])
  v=u.copy();v[k-1:]+=99
  np.testing.assert_array_equal(residuals(v)[:k,3],q[:k,3])
 x=rng.normal(size=(n,9));x[:,1]=u;x[:,2]=rng.integers(0,2,n)
 r=record(x)
 np.testing.assert_allclose(r[0,2]-r[:,2],r[:,11]-r[:,12],atol=1e-10)
 assert r[2,14]<=2*r[4,14]+1e-9
print('Direct prefix, prefix invariance, delayed control, constant shift and energy checks passed.')
@t.no_grad()
def test(arch):
 m=make(192,arch,12,'cpu');m.flag=t.nn.Parameter(t.randn(192))
 probe=t.nn.Linear(192,1)
 with np.load('../xpiececontext-v1/views.npz') as f:
  info=[t.tensor(f[k]) for k in ('table','width')]
 info.extend([t.tensor(np.load('../xpiececontext-v1/freq.npy')<10),t.tensor(np.load('../xpiececontext-v1/shape.npy'))])
 heads={}
 for arm,n in [('A',1),('H',193)]:heads[arm]=((t.zeros(n),t.ones(n),t.randn(n+1,dtype=t.double)*.06),1.1)
 n=np.array([151,152,153,178]+[151]*28)
 x=t.randint(2046,(int(n.sum()),))
 out=panel(m,x,n,info,.98,heads,32)[0]
 refs=[]
 for doc in x.split(n.tolist()):
  w=doc.unfold(0,151,1);marks=masks(w[:,:-1],info[0])
  z=forward(m,probe,w,marks)[1]
  z=t.cat([z[0],z[1:,-1]],0)*.98
  c=compress(states(m,w,info,.98),heads).reshape(len(w),150,9)
  c=t.cat([c[0],c[1:,-1]]).numpy()
  r=info[2]
  g=z.double()[:,r].logsumexp(1)-z.double()[:,~r].logsumexp(1)
  offs=t.tensor(residuals(c[:,1]))+t.tensor(c[:,0,None])-g[:,None]
  per=[]
  for a in offs.T:
   logits=z.double()+r.double()*a[:,None]
   y=doc[1:]
   per.append([t.nn.functional.cross_entropy(logits,y,reduction='sum').item(),float((logits.argmax(1)==y).sum())])
  refs.append(per)
 np.testing.assert_allclose(out[:,2:4],np.sum(refs,0),rtol=0,atol=1e-4)
 print(arch,'full rolling direct softmax and top-one match')
for a in ('dot','radial'):test(a)
