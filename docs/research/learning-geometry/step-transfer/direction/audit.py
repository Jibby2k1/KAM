from analyze import *
res=json.load(open('results.json'))
for a,arm in enumerate(['dot','radial']):
 for i in range(9):
  path=f'receipts/{arm}{12001+i}.npz'
  f=np.load(path)
  x=f['rows']
  assert np.unique(f['ids']).size==384
  assert (x[...,5]>0).all()
  assert np.all(x[...,1]>=-1e-12)
  if not i:tot=np.zeros((10,3,3))
  tot+=x[:,:,:,[0,1,3]].sum(0)
 m=tot*1000/(9*48)
 np.testing.assert_allclose(res['means'][a],m,atol=1e-12)
 for j,(u,v) in enumerate([(0,3),(0,2),(0,4),(4,5)]):
  np.testing.assert_allclose(res['contrasts'][a][j],m[u,1:]-m[v,1:],atol=1e-12)
 for j,(u,v) in enumerate([(7,8),(8,7)]):
  share=m[u]-m[9]+.5*(m[0]+m[9]-m[u]-m[v])
  np.testing.assert_allclose(res[['current','carried'][j]][a],share,atol=1e-12)
 print(arm,'means, contrasts and component allocation verified')
