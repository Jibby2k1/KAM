from analyze import *
rows=[]
for m in models:
 for j in range(2):
  a,stats=load(m,j)
  cross=average(a,False)*1000
  # Slope per evaluation block for each donor step. Recover derivative by adding KL.
  v=(a[...,0]+a[...,2])*1000
  for i,geom in enumerate(metrics):
   for k in [0,1,2,8,9]:
    scale=stats[:,:,i,k,1]
    quad=stats[:,:,i,k,2]
    slope=v[:,:,:,i,k]
    by_length=average(slope*.01/scale[:,None,:,None],False)
    by_kl=average(slope*np.sqrt(1e-6/quad)[:,None,:,None],False)
    rows.append(dict(model=m,slice=j,geometry=geom,arm=arms[k],parameter=by_length.mean(),fisher=by_kl.mean(),positive=int(sum(by_length.mean((1,2))>0))))
    if i==1 and k<3:
     ref=next(r for r in rows if r['model']==m and r['slice']==j and r['geometry']=='euclidean' and r['arm']==arms[k])
     np.testing.assert_allclose([by_length.mean(),by_kl.mean()],[ref['parameter'],ref['fisher']],rtol=0,atol=1e-8)
save('separate',rows)
