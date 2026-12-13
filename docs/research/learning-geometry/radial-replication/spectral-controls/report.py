import csv,numpy as np,glob
rows=[]
for path in sorted(glob.glob('*.npz.npy')):
 m,seed,arm=path.split('-')
 for s,z in zip(['XSum','arXiv'],np.load(path)):
  assert z.shape==(64,16) and np.isfinite(z).all()
  assert np.all(z[:,2]<=z[:,9]+1e-8) and np.all(z[:,4]>=z[:,11]-1e-8)
  for kind,k in [('mean',2),('signs',9)]:
   lo,f,hi,x,y,kx,ky=z[:,k:k+7].T
   ok=(lo<=f)&(f<=hi);close=(lo<=1.25*f)&(.8*f<=hi)
   np.testing.assert_allclose((x+y)/2,np.clip(f,lo,hi),atol=1e-9)
   if k==9:np.testing.assert_allclose(x,y,atol=1e-9)
   rate=(kx+ky)/(2*z[:,1])
   rows.append(dict(model=m,arm=arm[0],source=s,rule=kind,exact=ok.sum(),within=close.sum(),too_high=(f>hi).sum(),too_low=(f<lo).sum(),median_f_to_max=np.median(f/hi),finite_matched=((rate>=.8)&(rate<=1.25)&ok).sum(),median_fd_err=np.median(abs(f/z[:,0]-1))))
   print(m,arm[0],s,kind,ok.sum(),close.sum(),round(np.median(f/hi),3))
with open('aggregate.csv','w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for rule in ['mean','signs']:
 group=[r for r in rows if r['rule']==rule]
 print(rule,len(group),{k:sum(r[k] for r in group) for k in ('exact','within','too_high','too_low','finite_matched')})
