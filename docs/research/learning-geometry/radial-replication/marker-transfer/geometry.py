import csv,numpy as np
rng=np.random.default_rng(520)
rows=[]
for src in ['newsfit','medfit','xsum','arxiv','c4']:
 path='../xpiecesign-v1/' if 'fit' in src else ''
 a=np.load(path+src+'-span.npy')>1
 assert a.shape[1]==150 and not a[:,0].any()
 n=np.zeros_like(a,dtype=int)
 for i in range(1,a.shape[1]):n[:,i]=(n[:,i-1]+1)*a[:,i]
 y=np.arange(a.shape[1]);np.testing.assert_array_equal(n,y-np.maximum.accumulate(y*(~a),axis=1))
 q=np.percentile(n,[50,95,99,100],method='inverted_cdf')
 for j,count in enumerate(np.bincount(n.ravel())):
  rows.append(dict(source=src,run=j,positions=count,max_gain=np.sqrt(1+2*j)))
 print(src,n.size,a.sum(),q,np.sqrt(1+2*q))
 P=np.roll(np.eye(192),38,axis=0)
 for mask in [a[0],a[n.max(1).argmax()]]:
  x=rng.normal(size=(150,192))
  z=x.copy()
  z[mask]=(x[mask]+np.roll(np.roll(x,1,axis=0),38,axis=1)[mask])/np.sqrt(2)
  for j in range(150):
   if mask[j]:z[j]=np.sqrt(2)*z[j]-P@z[j-1]
  np.testing.assert_allclose(z,x,atol=1e-12)
for j in range(max(r['run'] for r in rows)+1):
 D=np.eye(j+1)+np.diag(np.ones(j),-1);D[1:]/=np.sqrt(2)
 exact=np.linalg.inv(D)[-1:]
 w=(-1.)**np.arange(j+1);w[1:]*=np.sqrt(2)
 np.testing.assert_allclose(exact[0],w*(-1.)**j,atol=1e-12)
 np.testing.assert_allclose(np.linalg.svd(exact,compute_uv=False)**2,[1+2*j])
print('Inverse and sharp gain passed')
with open('geometry.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
