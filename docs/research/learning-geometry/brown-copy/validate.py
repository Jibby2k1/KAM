from visible import *
s=json.load(open('summary.json'))
size=tape('W','brown')['size'][:,1].reshape(-1,4).sum(1)
for k in 'WF':
 fs=[np.load('receipts/transfer'+k+str(seed)+'.npz') for seed in range(8711,8714)]
 for q in ['dot','radial']:
  r=s['panels'][k+q]
  for pair in ['raw-joint','explicit-union','sham-union']:
   a,b=pair.split('-')
   x=np.stack([(f[q+a]-f[q+b]).reshape(-1,4).sum(1) for f in fs])/np.log(2)
   rng=np.random.default_rng(88140)
   boot=[]
   for j in range(32):
    ix=rng.integers(500,size=(500,500))
    boot.extend(x.mean(0)[ix].sum(1)/size[ix].sum(1))
   np.testing.assert_allclose(np.quantile(boot,[.025/12,1-.025/12]),r[pair]['interval'],rtol=0,atol=1e-11)
   np.testing.assert_allclose(x.sum(1)/size.sum(),r[pair]['seeds'],rtol=0,atol=1e-11)
  print(k,q,'intervals and seeds reproduced')
