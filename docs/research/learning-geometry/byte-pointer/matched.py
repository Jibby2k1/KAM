from count_ref import *
groups=np.load('groups.npy')
assert np.array_equal(np.unique(groups),np.arange(227))
rng=np.random.default_rng(87412)
idx=rng.integers(227,size=(16000,227))
def stats(d,size):
 u=np.bincount(groups,size)
 v=np.bincount(groups,d.mean(0))/np.log(2)
 bs=v[idx].sum(1)/u[idx].sum(1)
 return dict(mean=v.sum()/u.sum(),seeds=(d.sum(1)/size.sum()/np.log(2)).tolist(),interval=np.quantile(bs,[.025/12,1-.025/12]).tolist())
out={};traces={}
for k in 'WF':
 files=[np.load('receipts/res'+k+str(j)+'.npz') for j in range(8711,8714)]
 counts=np.load('count'+k+'.npz')
 for q in ['dot','radial']:
  result=out[k+q]={}
  for arm in ['fixed','learn','sham']:
   a=np.stack([f[q+arm+'trace'] for f in files])
   traces[k+q+arm]=a.reshape(3,16,32,3).mean(2).tolist()
  for i,n in enumerate(names):
   size=np.load(path(k,n))['size'][:,1]
   arr={arm:np.stack([f[q+arm+n] for f in files]) for arm in ['raw','fixed','learn','sham']}
   r,l=arr['raw'],arr['learn']
   if n!='joss':
    for j in range(3):
     parent=np.load('../xbyte-neural-v1/receipts/'+k+str(j+8711)+'.npz')[q+'512'][i,:,1]
     np.testing.assert_allclose(r[j,:,0],parent,atol=2e-5 if k=="F" else 0,rtol=0)
   for arm,x in arr.items():
    np.testing.assert_array_equal(x[:,:,5],r[:,:,5])
    np.testing.assert_allclose(x[:,:,0],x[:,:,1]-(0 if arm=='raw' else x[:,:,3 if arm=='sham' else 2]),rtol=0,atol=1e-10)
   cols={arm:x[:,:,0] for arm,x in arr.items()}
   cols.update(post=r[:,:,1]-r[:,:,2],off=l[:,:,1],shift=l[:,:,1]-l[:,:,3],count=counts[n][:,0][None],copycount=counts[n][:,1][None])
   def rate(d):return d.sum(1).mean()/size.sum()/np.log(2)
   res=result[n]=dict(cost={key:rate(d) for key,d in cols.items()},gate=l[:,:,6].sum()/l[:,:,5].sum(),shamgate=arr['sham'][:,:,6].sum()/l[:,:,5].sum(),inactive=rate(r[:,:,4]-l[:,:,4]),active=int(r[0,:,5].sum()),bytes=int(size.sum()))
   if n=='joss':
    res['gain']={key:stats(cols[key]-cols['learn'],size) for key in ['raw','fixed','sham','post','off','shift']}
    print(k,q,res['active'],round(res['gate'],3),round(res['shamgate'],3),np.round(list(res['cost'].values()),5),np.round([v['interval'] for v in res['gain'].values()],5))
Path('summary.json').write_text(json.dumps(out,indent=2))
Path('trace.json').write_text(json.dumps(traces))
