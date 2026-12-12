from pathlib import Path
import numpy as np
old=Path('../xradial-online-v1')
x=np.load(old/'bills.npy')
cat=np.load('category.npy')[x[:,1:]]
e=np.load('edits.npz')
i,a,b=e['eligible'].T
pos=b[:,None]-1+np.arange(12)
both=e['changed'].min(1)>0
mask=e['mask'][both]
assert mask[:,0].all() and mask.sum()==15725 and both.sum()==1346
assert np.array_equal(mask,(cat[i[:,None],pos]>=2)[both])
def log(d,n):
 f,=(d/'receipts').glob(f'slurm-*_{n}.out')
 rows=[s for s in f.read_text().splitlines() if s.startswith(('dot','radial','base '))]
 assert len(rows)==28
 return rows
data={k:[] for k in ['cost','description','window']}
err=0.
for n in range(18):
 assert log(Path('.'),n)==log(old,n+18)
 f=Path('receipts')/f'pair{2+n//9}_{20401+n%9}.npz'
 with np.load(f) as r,np.load(old/f) as ref:
  for order in '01':
   for arm in ['dot','radial']:
    k=arm+order
    for ext in ['', 'loss','norm','stats','temp']:
     err=max(err,float(np.abs(r[k+ext]-ref[k+ext]).max()))
     np.testing.assert_allclose(r[k+ext],ref[k+ext],rtol=0,atol=1e-7)
    p=r[k+'per']
    np.testing.assert_allclose(p.mean(1),ref[k][0,2048:3570,0],rtol=0,atol=1e-7)
    v=r[k+'edit']
    np.testing.assert_allclose(v[0],p[i[:,None],pos],rtol=0,atol=1e-7)
    for j in range(2):
     same=e['changed'][:,j]==0
     np.testing.assert_allclose(v[j+1,same],v[0,same],rtol=0,atol=1e-7)
    w=v[:,both]
    def avg(s):return (w[:,:,s]*mask[:,s]).sum(-1)/mask[:,s].sum(-1)
    data['window'].append(np.stack([avg(slice(None)),w[:,:,0],avg(slice(1,None))]))
    data['cost'].append([p[cat==c].sum()/p.size for c in range(5)])
    data['description'].append(r[k+'description'])
for k,v in data.items():data[k]=np.array(v).reshape(2,9,2,2,*np.shape(v[0]))
np.savez_compressed('summary.npz',counts=np.bincount(cat.ravel()),**data)
print('432 hashes, 72 trajectories, 551952 held predictions (document means), identity and unchanged controls passed. Maximum replay deviation',err)
