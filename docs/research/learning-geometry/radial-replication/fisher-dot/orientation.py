from analysis import *
# Descriptive sensitivity analysis. Choose the direction of every edit on calibration.
rows=[]
for arch,keys in [('dot','D'),('radial','RP')]:
 for s in range(46101,46110):
  with read(Path('receipts')/f'{arch}-{s}-I.npz') as d:
   for key,r in zip(keys,d['effects'].transpose(1,0,2,3,4,5)):
    for i,p in enumerate(['cal','dev','text']):
     v=r[:,0,1,i]
     temp=r[:,5,1,i]
     sign=np.where(r[:,0,1,0,2]>0,-1.,1.)
     rows.append(dict(arm=key,seed=s,panel=p,flips=sum(sign<0),signed=(sign*v[:,2]).mean(),temperature=temp[:,2].mean(),absolute=np.abs(v[:,2]).mean(),cost=v[:,0].mean()/1e-9))
save('orientation',rows)
for p in ('dev','text'):
 for k in 'DRP':
  z=[r for r in rows if r['panel']==p and r['arm']==k]
  print(p,k,sum(r['flips'] for r in z),*[round(np.mean([r[f] for r in z])*1e6,3) for f in ('signed','temperature','absolute')],sum(r['temperature']<-r['absolute'] for r in z))
