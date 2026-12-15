from test import *
a=np.load('weights.npz')
u,v=np.meshgrid(np.arange(10,101),np.arange(10,101))
x=u.flatten()[:,None]*np.array([1,1,-1,-1])[None,:]/100
y=v.flatten()[:,None]*np.array([1,-1,1,-1])[None,:]/100
z=np.stack([x,y,np.ones_like(x)],-1).reshape(-1,3)
lbl=np.sign(x*y)
with open('grid.csv','w') as f:
 w=csv.writer(f);w.writerow('mode edit full equal separated'.split())
 for key in 'affine additive bend product joint staged half symmetric equalExperts experts'.split():
  p=a['binding_'+key]
  r=p[:,:3]@z.T;s=p[:,3:6]@z.T;h=p[:,6:9]@z.T
  add=r+p[:,3:5]@abs(z[:,:2]).T
  mul=p[:,5:6]*(z[:,0]*z[:,1])[None,:]
  for edit in (['native','hard'] if key=='experts' else ['native']):
   g=(h>0).astype(float) if edit=='hard' else 1/(1+np.exp(-h))
   out=dict(affine=r,additive=add,bend=r+p[:,5:6]*abs(h),product=r+mul,joint=add+mul,staged=add+mul,half=(r+s)/2).get(key,g*r+(1-g)*s)
   direct=logits(t.tensor(p),t.tensor(z),key,edit=edit).numpy()
   np.testing.assert_allclose(out,direct,atol=1e-12,rtol=1e-12)
   hits=(out.reshape(10,-1,4)*lbl>0).all(-1)
   w.writerow([key,edit,*[np.median(hits[:,mask.flatten()].mean(1)) for mask in [u>0,u==v,abs(u-v)>=60]]])
