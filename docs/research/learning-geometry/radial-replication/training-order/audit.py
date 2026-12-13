"""Recompute aggregate estimates from paired windows and explicit crossed draws."""
from replay import *
import csv
gate()
tables=list(csv.DictReader(open('tests.csv')))
rng=np.random.default_rng(49221)
s=rng.integers(6,size=(200000,6))
o=rng.integers(4,size=(200000,4))
matrix=np.zeros((2,2,6,4))
for i in range(48):
 arch,seed,order=cell(i)
 with read(Path('receipts')/name(i)) as d:
  scores=d['score2048'][:,[1,3]]
  u=np.stack([scores[:1024].mean(0),scores[1024:1281].mean(0)/2+scores[1281:].mean(0)/2])
  matrix[:,:,seed-49201,order]+=u*(1 if arch=='dot' else -1)
for h,panel in enumerate(['grants','meetings']):
 for k,metric in enumerate(['cal','logrank']):
  x=matrix[h,k]
  v=next(t for t in tables if t['panel']==panel and t['metric']==metric)
  draws=x[s[:,:,None],o[:,None,:]].mean((1,2))
  lo,hi=np.quantile(draws,[.00625,.99375])
  np.testing.assert_allclose([lo,hi,x.mean()],[float(v[a]) for a in ('lo','hi','estimate')],atol=1e-11,rtol=0)
  assert int(v['positive_starts'])==sum(x.sum(1)>0)
  assert int(v['positive_orders'])==sum(x.sum(0)>0)
  assert int(v['positive_cells'])==(x>0).sum()
print('Reconstructed 4 estimates, all signs and interval endpoints by direct paired indexing.')
