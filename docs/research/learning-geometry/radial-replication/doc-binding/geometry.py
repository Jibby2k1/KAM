import numpy as np
from pathlib import Path
rows=[]
for k in (0,2):
 for j in range(31501,31510):
  with np.load(Path('receipts')/f'pair{k}_{j}.npz') as v:
   for o in '01':
    for arm in ['dot','radial']:
     z=np.diff(v[arm+o],axis=-1).reshape(6,44,2,2,2,2,2)
     # Move auxiliary assignment outside the real assignment and query axes.
     rows.append(z.swapaxes(-3,-2))
z=np.array(rows).reshape(2,9,2,2,6,44,2,2,2,2,2)
y=2*np.load('labels.npz')['first']-1
sign=y[:,None,None,None,None,None]*np.array([[1,-1],[-1,1]])
u=z.mean((-2,-1))
a=(z*np.array([[1,1],[-1,-1]])).mean((-2,-1))
q=(z*np.array([[1,-1],[1,-1]])).mean((-2,-1))
b=(sign*z).mean((-2,-1))
np.testing.assert_allclose((z*z).mean((-2,-1)),u*u+a*a+q*q+b*b,atol=1e-12)
positive=np.where(sign>0,z,np.inf).min((-2,-1))
negative=np.where(sign<0,z,-np.inf).max((-2,-1))
# For signed y the two correct cells lie on one diagonal.
np.testing.assert_allclose(positive-negative,2*(b-np.maximum(abs(a),abs(q))),atol=1e-12)
threshold=positive>negative
separate=b>abs(a)
assert np.all(threshold<=separate)
success=(sign*z>0).all((-2,-1))
assert np.all(success<=threshold)
u0=(z-z.mean(-2,keepdims=True))*sign
assert np.all((u0>0).all((-2,-1))==separate)
stat=np.stack([u*u,a*a,q*q,b*b,b,threshold,separate,success],axis=-1)
out=stat.mean((0,1,2,5,6,7,8))
fit=stat.mean((5,6,7,8))
np.testing.assert_allclose(fit[...,6],np.load('aggregate.npz')['fits'][...,4],atol=1e-12)
np.testing.assert_allclose(fit[...,4],np.load('aggregate.npz')['fits'][...,0],atol=1e-12)
np.savez_compressed('geometry.npz',fits=fit)
print('RMS offset, assignment, query, binding. Mean signed interaction. Shared oracle, per-query oracle, actual.')
for v in out:
 print(np.column_stack([np.sqrt(v[:,:4]),v[:,4:]]))
 print('binding energy fraction of response',v[:,3]/(v[:,1]+v[:,3]))
print('Counts at final of',36*44*8,stat[:,:,:,:,-1,...,5:].sum((0,1,2,4,5,6,7)))
# For each query, half the log-odds change oriented toward its own correct digit.
correct=(sign*z).mean(-2)
points=np.stack([correct[...,0],correct[...,1]],-1)
assert np.array_equal((points>0).all(-1),separate)
np.savez_compressed('cloud.npz',points=np.stack([points[:,:,:,i,-1].reshape(-1,2) for i in (0,1)]))
