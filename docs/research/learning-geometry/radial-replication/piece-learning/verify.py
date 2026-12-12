"""Recompute aggregate controls and intervals from the uncollapsed loss sums."""
from pathlib import Path
import numpy as np
import csv
z=np.load('aggregate.npz')
v=z['sums']; n=z['counts']
assert v.shape==(2,9,7,2,2,2,2,2,64,4)
assert np.all(v>=0) and np.isfinite(v).all()
assert (n.sum(-1)==1200).all()
np.testing.assert_array_equal(v[:,:,0],np.broadcast_to(v[:,:,0,:,0:1,0:1],v[:,:,0].shape))
assert z['geometry'].shape==(2,9,7,3,2)
assert np.all(z['geometry'][:,:,0]==0)
summary=Path('summary.md').read_text().splitlines()[2:]
gen=np.random.default_rng(31511)
s=gen.multinomial(9,[1/9]*9,size=40000)
b=gen.multinomial(64,[1/64]*64,size=40000)
conditions=list(csv.DictReader(open('conditions.csv')))
checkpoints=list(csv.DictReader(open('checkpoints.csv')))
geometry=list(csv.DictReader(open('geometry.csv')))
for h in range(2):
 for step in range(7):
  g=geometry.pop(0)
  np.testing.assert_allclose([float(x) for x in list(g.values())[2:]],z['geometry'][h,:,step].mean(0).flatten(),atol=1e-13)
 for k in range(2):
  for step in range(7):
   val=v[h,:,step,k]
   for event in range(5):
    mask=np.arange(4)==event if event<4 else np.ones(4,dtype=bool)
    nt=n[k][:,mask].sum()
    for i,j in ((0,0),(0,1),(1,0),(1,1)):
     row=conditions.pop(0)
     cells=val[:,i,j][...,mask].sum(axis=(0,3,4))/(nt*9)
     pref=(cells[0,1]+cells[1,1]-cells[0,0]-cells[1,0])/2
     assert nt==int(row['targets'])
     np.testing.assert_allclose([float(row['preference']),float(row['mean_loss'])],[pref,cells.mean()],atol=1e-12)
     if i==j:np.testing.assert_allclose(float(row['native_loss']),cells[i,i],atol=1e-12)
   avg=val.sum(axis=-1).mean(axis=(0,5))/1200
   pref=(avg[...,1]-avg[...,0]).mean(axis=2)
   cc,cd,dc,dd=pref.flatten()
   table=((cc-dd)+(cd-dc))/2
   reader=((cc-dd)-(cd-dc))/2
   dmg=(avg[0,1]+avg[1,0]-avg[0,0]-avg[1,1]).mean()/2
   rr=checkpoints.pop(0)
   np.testing.assert_allclose([float(x) for x in list(rr.values())[3:]],[cc,cd,dc,dd,cc-dc,cd-dd,cc-cd,dc-dd,table,reader,cc+dd-dc-cd,dmg],atol=1e-12)
  mixed=val[:,0,1]-val[:,1,0]
  diff=(mixed[:,:,1]-mixed[:,:,0]).sum((1,3))/(2*1200)
  samples=np.einsum('bi,ij,bj->b',s,diff,b,optimize=False)/576
  lo,hi=np.quantile(samples,[.00625,.99375])
  row=summary.pop(0)
  assert f'{table:+.5f} | {reader:+.5f} | {diff.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] | {(diff.sum(1)<0).sum()}/9 | {dmg:+.5f}' in row
assert not any((conditions,checkpoints,summary,geometry))
print('Verified 560 condition means, 28 checkpoint rows, 14 geometry rows and four adjusted intervals.')
