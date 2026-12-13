from replay import *
import csv
gate()
a=np.empty((2,5,6,4))
for i in range(24):
 with read(Path('receipts')/names(i)[-1]) as d:
  x=d['losses'][0]
  for h,y in enumerate([x[:1024].mean(0),.5*(x[1024:1281].mean(0)+x[1281:].mean(0))]):
   c,anchor,b,dot,rad,pd,pr,qd,qr=y
   a[h,:,i%6,i//6]=[c-pr,b-pr,pd-pr,qr-pr,(pd-pr)-(qd-qr)]
rng=np.random.default_rng(49411)
s=rng.integers(6,size=(200000,6))
o=rng.integers(4,size=(200000,4))
records=list(csv.DictReader(open('tests.csv')))
assert len(records)==10
for h,panel in enumerate(['grants','meetings']):
 for k,test in enumerate(['C-Pradial','B-Pradial','Pdot-Pradial','g_radial','g_radial-g_dot']):
  v=a[h,k]
  t=next(r for r in records if r['panel']==panel and r['contrast']==test)
  y=v[s[:,:,None],o[:,None,:]].mean((1,2))
  np.testing.assert_allclose([v.mean(),*np.quantile(y,[.0025,.9975])],[float(t[q]) for q in ('estimate','lo','hi')],atol=1e-12,rtol=0)
  assert int(t['positive_starts'])==sum(v.sum(1)>0) and int(t['positive_orders'])==sum(v.sum(0)>0)
print('Verified 10 paired contrasts, start and order signs, and 20 interval endpoints by explicit grid indexing.')
