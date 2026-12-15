import numpy as np,csv,hashlib,json
from pathlib import Path
reg=json.loads(Path('../../experiment-archive/receipts/kam-xoffsets-v1.json').read_text())
def bounds(v,w):
 norm=np.linalg.norm(v,axis=-1)
 d=v/norm[...,None]
 dot=np.abs((d[:,0]*d[:,1]).sum(-1))
 det=np.abs(np.linalg.det(d))
 # distance from the best pair of parallel or perpendicular axes
 r=np.minimum(dot,det)**2/(1+np.maximum(dot,det))
 weight=w*norm[:,None,:]
 sig=np.linalg.svd(weight,compute_uv=False)
 lo=sig[:,1]**2*r
 u,_,vh=np.linalg.svd(d)
 orth=u@vh
 x=d@orth.swapaxes(1,2)
 def gap(z):
  return (abs(z[...,0]+z[...,1])-abs(z[...,0]-z[...,1]))/2
 assert (dot<det).all()
 np.testing.assert_allclose((gap(x)**2).sum(1),r,atol=1e-14,rtol=0)
 hi=((weight@gap(x)[...,None])**2).sum((1,2))
 assert (hi>=lo-1e-15).all()
 return dot,lo,hi
with open('axes.csv','w') as file:
 wr=csv.writer(file)
 wr.writerow('seed arm block mean_abs_cos lower polar'.split())
 for j in range(32):
  k=f'receipts/state-{j}.npz'
  p=Path('../offsets')/k
  assert hashlib.sha256(p.read_bytes()).hexdigest()==reg['files'][k]
  with np.load(p) as f:
   for h in 'NC':
    for b in range(2):
     c=f[h+'startVcurve'][b].astype(float)
     dot,lo,hi=bounds(c[...,:4].reshape(-1,2,2),c[...,6:].reshape(-1,2,2))
     assert lo.min()>0
     wr.writerow([j//2,'OP'[j%2]+h,b+1,dot.mean(),np.sqrt(lo.mean()/2),np.sqrt(hi.mean()/2)])
rows=list(csv.DictReader(open('axes.csv')))
for a in ['ON','OC','PN','PC']:
 print(a,*[np.mean([float(r[k]) for r in rows if r['arm']==a]) for k in ['mean_abs_cos','lower','polar']])
