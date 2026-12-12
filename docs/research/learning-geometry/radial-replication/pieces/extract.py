from pieces import *
p=Path('receipts')
old=Path('../xradial-docbind-v1/receipts')
def hashes(d,j,k):
 f,=d.glob(f'slurm-*_{j}.out')
 return [x for x in f.read_text().splitlines() if x.startswith(k+' ')]
panels=[]
for n,x in sources():
 if n.endswith('fit'):continue
 l=np.load(n+'-span.npy')
 assert (lengths(x[:,:-1],table())==l).all()
 r=repeat(x,l)
 panels.append([np.ones_like(l,bool),l>0,l==0,r>0,(r==2)|(r==4),(r==1)|(r==3)])
def totals(masks):
 return np.array([[m.reshape(64,-1).sum(-1) for m in panel] for panel in masks])
counts=totals(panels)
assert np.all(counts[:,0]==counts[:,1]+counts[:,2]) and np.all(counts[:,3]==counts[:,4]+counts[:,5])
out=[]
for j in range(18):
 seed=31501+j%9;cell=2*(j//9);arm=['dot','radial'][j//9]
 prev=hashes(old,j%9,arm+'0')
 assert len(prev)==6 and prev==hashes(p,j,arm+'0')
 with np.load(old/f'pair0_{seed}.npz') as b,np.load(p/f'pair{cell}_{seed}.npz') as a:
  for key in ['loss','norm']:np.testing.assert_array_equal(a['0'+key],b[arm+'0'+key])
  for k in range(3):
   assert hashes(p,j,arm+str(k))[0].split()[1:]==prev[0].split()[1:]
   assert np.isfinite(a[str(k)+'loss']).all()
   results=[]
   for i,masks in enumerate(panels):
    z=a[f'{k}_{i}']
    assert z.shape==masks[0].shape+(2,) and np.isfinite(z).all() and z.min()>=0 and (z[...,1]<=1).all()
    results.append(np.stack([(z*mask[...,None]).reshape(64,-1,2).sum(1,dtype=np.float64) for mask in masks]))
   out.append(results)
z=np.array(out).reshape(2,9,3,4,6,64,2)
np.testing.assert_allclose(z[:,:,:,:,0],z[:,:,:,:,1]+z[:,:,:,:,2],rtol=1e-10)
np.savez_compressed('aggregate.npz',sums=z,counts=counts)
print('108 raw hashes, full raw losses and norms exact. All 54 starts paired. Finite predictions with subgroup denominators checked.')
