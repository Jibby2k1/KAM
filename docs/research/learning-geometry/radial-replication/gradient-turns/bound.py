from analysis import *
out=[]
t=.70710
for a in 'IDMR':
 for s in range(46101,46110):
  with load(old/'receipts'/f'radial-{s}-{a}.npz') as d:
   g=d['geometry'][-512:].astype(float)
  c=g[:,2].mean()
  z=g[:,5:7].sum(1).mean()
  out.append(dict(arm=a,seed=s,cos=c,zero_union_upper=z,lower=max(0,(t-c-.00001-t*z)/(1+t))))
save('angle_bound',out)
