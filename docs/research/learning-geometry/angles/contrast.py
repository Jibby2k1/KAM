import numpy as np,hashlib,json,csv
from pathlib import Path
reg=json.loads(Path('../../experiment-archive/receipts/kam-xoffsets-v1.json').read_text())
points=np.array([[1,1],[1,-1],[-1,1],[-1,-1]],float)
design=np.column_stack([np.ones(4),points])
cross=points.prod(1)
def measure(v,w,axis):
 a=v@axis.swapaxes(-2,-1)
 q=np.abs(a@points.T)
 out=w@q
 u=out@cross/4
 pred=w@((np.abs(a[...,0]+a[...,1])-np.abs(a[...,0]-a[...,1]))/2)[...,None]
 np.testing.assert_allclose(u,pred[...,0],atol=1e-13,rtol=0)
 res=out-out@design@np.linalg.pinv(design)
 np.testing.assert_allclose(res,u[...,None]*cross,atol=1e-13,rtol=0)
 return np.sqrt(np.mean(u**2)),np.sqrt(np.mean(out**2))
with open('contrast.csv','w') as file:
 wr=csv.writer(file)
 wr.writerow('seed arm block basis model rms amplitude'.split())
 for j in range(32):
  k=f'receipts/state-{j}.npz'
  p=Path('../offsets')/k
  assert hashlib.sha256(p.read_bytes()).hexdigest()==reg['files'][k]
  with np.load(p) as f:
   for h in 'NC':
    for b in range(2):
     def get(tag):
      c=f[h+tag+'curve'][b].astype(float)
      assert (c[...,4:6]==0).all()
      return c[...,:4].reshape(-1,2,2),c[...,6:].reshape(-1,2,2)
     ref,w0=get('dictionary')
     v,w=get('startV')
     unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
     for name,basis in [('raw',np.eye(2)),('initial',unit(ref))]:
      for variant,z,t in [('frozen',ref,w0),('trained',v,w),('scale',unit(ref)*np.linalg.norm(v,axis=-1,keepdims=True),w),('angle',unit(v)*np.linalg.norm(ref,axis=-1,keepdims=True),w)]:
       r,s=measure(z,t,basis)
       if name=='initial' and variant in ('frozen','scale'):assert r<1e-13
       wr.writerow([j//2,'OP'[j%2]+h,b+1,name,variant,r,s])
