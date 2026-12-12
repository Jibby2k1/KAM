import numpy as np
from pathlib import Path
r=np.load('summary.npz')
x=np.load('../xradial-online-v1/bills.npy')
m=np.isin(x[:,1:],[9,10,11,12,13,32])
assert m.sum()==40622
e=np.load('edits.npz')
ix=np.where(np.any(e['horiz']!=e['permuted'],1)&np.any(e['permuted']!=x[e['eligible'][:,0]],1))[0]
assert len(ix)==1346
row,start,end=e['eligible'][ix].T
m2=~m[row[:,None],end[:,None]+np.arange(-1,11)]
for f in sorted(Path('receipts').glob('pair*.npz')):
 half,seed=int(f.stem[4])-2,int(f.stem[6:])-20401
 with np.load(f) as t:
  for o in (0,1):
   a,b='radial'+str(o),'dot'+str(o)
   p=t[a+'per']-t[b+'per']
   c=np.diff(r['cost'][half,seed,o],axis=0).ravel()
   np.testing.assert_allclose([p[m].sum()/p.size,p[~m].sum()/p.size],[c[:2].sum(),c[2:].sum()],atol=1e-12)
   v=t[a+'edit'][:,ix]-t[b+'edit'][:,ix]
   g=np.nanmean(np.where(m2,v,np.nan),axis=-1)
   np.testing.assert_allclose(g,np.diff(r['window'][half,seed,o],axis=0)[0,0],atol=1e-12)
print('All whitespace totals and 36 paired window comparisons independently checked.')
