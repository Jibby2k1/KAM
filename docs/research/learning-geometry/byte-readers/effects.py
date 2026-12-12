from reader import *
ref=np.load('reference.npz')
mask=np.stack([ref[n][:,0]>0 for n in names])
result={}
for k in 'WF':
 sizes=np.stack([np.load(k+n+'.npz')['size'][:,1] for n in names])
 out=result[k]={}
 files=[np.load('receipts/patch'+k+str(j)+'.npz') for j in range(8711,8714)]
 for j,f in enumerate(files):
  parent=np.load('receipts/'+k+str(8711+j)+'.npz')
  for arm,base in [('dot','off'),('radial','aligned')]:
   np.testing.assert_array_equal(f[arm+base],parent[arm+'512'])
 for metric,u in [('repeat',mask),('native',sizes)]:
  loss={}
  for key in files[0].files:
   x=np.stack([f[key] for f in files])
   loss[key]=(-np.log2(x[:,:,:,0])*mask if metric=='repeat' else x[:,:,:,1]/np.log(2))
  gain=loss['dotoff']-loss['radialaligned']
  restore=loss['radialoff']-loss['radialaligned']
  residual=loss['dotoff']-loss['radialoff']
  np.testing.assert_allclose(gain,restore+residual,atol=1e-12)
  data=np.stack([gain,restore,residual,loss['radialsham']-loss['radialaligned'],loss['dotoff']-loss['dotaligned'],loss['dotsham']-loss['dotaligned']],-1)
  seed=(data.sum(2)/u.sum(1)[None,:,None]).mean(1)
  rng=np.random.default_rng(87113)
  boot=np.zeros((12000,6))
  for i in range(4):
   values=data.mean(0)[i].reshape(768,4,6).sum(1)
   denom=u[i].reshape(768,4).sum(1)
   for j in range(24):
    ix=rng.integers(768,size=(500,768))
    boot[500*j:500*j+500]+=values[ix].sum(1)/denom[ix].sum(1)[:,None]/4
  out[metric]=dict(means=seed.mean(0).tolist(),seeds=seed.tolist(),ci=np.quantile(boot,[.025,.975],axis=0).T.tolist())
  print(k,metric,np.round(seed.mean(0),5),flush=True)
Path('effects.json').write_text(json.dumps(result,indent=2))
