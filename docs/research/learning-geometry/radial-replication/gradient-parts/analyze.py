from maputil import *
import hashlib
rng=np.random.default_rng(49118)
draw=lambda n:rng.multinomial(n,[1/n]*n,180000)/n
sw=draw(9);bw=[draw(8) for s in sources]
rows=[];tests=[];norms=[]
for m in models:
 ds=[]
 for seed in range(46101,46110):
  name=f'{m}-{seed}-C.npz'
  r=Path('receipts')/name
  assert hashlib.sha256(r.read_bytes()).hexdigest()==Path(str(r)+'.sha256').read_text().split()[0]
  with np.load(r) as d,np.load('../xpiecegradientmap-v1/receipts/'+name) as old:
   np.testing.assert_array_equal(d['trace'],old['trace'])
   for k in [0,1]:np.testing.assert_allclose(d['data0'][:,:,k],old['map2048'][:,0,k*5:k*5+5],atol=1e-10,rtol=0)
   ds.append(dict(d))
 for idx in [0,1]:
  a=np.stack([d[f'data{idx}'] for d in ds])*1000
  norm=np.stack([d[f'norm{idx}'] for d in ds])
  assert a.shape==(9,5,5,6,8,5)
  assert np.isfinite(a).all() and np.all(norm>0)
  for i,s in enumerate(sources):
   norms.append(dict(model=m,slice=idx,source=s,**dict(zip('FSUMYQ',norm[:,i].mean(0)))))
  np.testing.assert_allclose(a[...,2],a[...,3]+a[...,4],atol=1e-9)
  assert (a[...,2]-a[...,0]).min()>-1e-8
  slope=a[...,2]
  rel=slope*norm[:,None,:,:,None]/norm[:,None,:,0:1,None]
  np.testing.assert_allclose(rel[:,:,:,0],rel[:,:,:,2]+rel[:,:,:,4],atol=1e-8)
  np.testing.assert_allclose(rel[:,:,:,2],rel[:,:,:,3]+rel[:,:,:,5],atol=1e-8)
  for same in [True,False]:
   def avg(x):return np.stack([x[:,j,[k for k in range(5) if (j==k)==same]].mean(1) for j in range(5)],1)
   h=avg(a[...,0]);r=avg(rel);grad=avg(slope)
   full,shift,uniform,marginal,y,q=h.transpose(2,0,1,3)
   yd=r[:,:,4]
   renorm=r[:,:,2]-grad[:,:,2]
   cost=grad[:,:,0]-full-grad[:,:,2]+uniform
   np.testing.assert_allclose(full-uniform,yd+renorm-cost,atol=1e-9)
   ids=dict(model=m,slice=idx,targets='same' if same else 'other')
   row=dict(**ids,**dict(zip('FSUMYQ',h.mean((0,1,3)))),Mpart=r[:,:,3].mean(),Ypart=yd.mean(),minusQpart=r[:,:,5].mean(),renorm=renorm.mean(),kl_diff=cost.mean())
   rows.append(row)
   for key,x in [('FU',full-uniform),('SU',shift-uniform),('UM',uniform-marginal),('Ypart',yd)]:
    vals=sum(np.einsum('ij,ij->i',sw,bw[j]@x[:,j].T) for j in range(5))/5
    lo,hi=np.quantile(vals,[.025/32,1-.025/32])
    tests.append(dict(**ids,contrast=key,estimate=x.mean(),lo=lo,hi=hi,wins=int((x.mean((1,2))>0).sum())))
save('summary',rows);save('tests',tests);save('norms',norms)
for r in rows:print(r['model'],r['slice'],r['targets'],*(round(v,5) for v in list(r.values())[3:]))
