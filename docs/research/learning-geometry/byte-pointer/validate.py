from count_ref import *
s=json.load(open('summary.json'))
g=np.load('groups.npy')
assert np.array_equal(np.unique(g),np.arange(227))
rng=np.random.default_rng(87412)
freq=[]
for i in range(32):
 ix=rng.integers(227,size=(500,227))+227*np.arange(500)[:,None]
 freq.append(np.bincount(ix.ravel(),minlength=500*227).reshape(500,227))
freq=np.vstack(freq)
for k in 'WF':
 files=[np.load('receipts/res'+k+str(i)+'.npz') for i in range(8711,8714)]
 size=np.load(path(k,'joss'))['size'][:,1]
 div=freq@np.bincount(g,size)
 def scores(q,arm):
  return np.stack([f[q+arm+'joss'][:,0] for f in files])/np.log(2)
 def compare(y):
  values=freq@np.bincount(g,y.mean(0))/div
  return np.quantile(values,[.025/12,1-.025/12])
 for q in ['dot','radial']:
  r=s[k+q]['joss']
  for arm in ['raw','fixed','sham']:
   d=scores(q,arm)-scores(q,'learn')
   np.testing.assert_allclose(compare(d),r['gain'][arm]['interval'],atol=1e-11,rtol=0)
   assert r['gain'][arm]['interval'][0]>.001 and (d.sum(1)>0).all()
  print(k,q,'all three contrasts pass')
 a=scores('dot','learn')-scores('radial','learn')
 b=scores('dot','raw')-scores('radial','raw')
 print(k,'dot minus radial learned',a.sum(1).mean()/size.sum(),compare(a),'interaction', (a-b).sum(1).mean()/size.sum(),compare(a-b))
