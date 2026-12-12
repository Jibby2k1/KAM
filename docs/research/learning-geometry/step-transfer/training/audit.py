import numpy as np,json
from pathlib import Path
agg=np.load('aggregate.npz')
probes=np.load('../xstep-direction-v1/scores.npz')['x']
one=(probes[:,:,:,6,1,3]-probes[:,:,:,0,1,3])*1000
track=(agg['loss'][:,:,0].astype(float)-agg['loss'][:,:,1])*1000
assert abs(track[:,:,129]-one[:,:,0]).max()<.001
r=json.load(open('results.json'))
for i,arm in enumerate(['dot','radial']):
 for j in range(9):
  with np.load(f'receipts/{arm}{12001+j}.npz') as f:
   for k in range(4):
    for t,step in enumerate([256,512]):
     x=f[f's{k}_{step}']
     q=np.array([np.mean([sum(y[:,0])/sum(y[:,1]) for y in p]) for p in x])
     np.testing.assert_allclose(q,agg['rates'][i,j,k,t],atol=1e-11,rtol=0)
 print(arm,'local wins',int((one[i]>0).sum()),'of',one[i].size,'initial gain',one[i,:,0].mean(),'final primary wins',int((agg['gain'][i]>0).sum()))
assert (agg['gain']<0).all()
print('All 576 panel estimates verified. Max initial discrepancy in millinats',abs(track[:,:,129]-one[:,:,0]).max())
print('Ordinary vs replay length difference',np.max(abs(np.array(r['steps'])[:,0]-np.array(r['steps'])[:,3])))
np.savez_compressed('public.npz',one=one,track=track[:,:,128:],domain=agg['domain'],rates=agg['rates'],curve=agg['loss'].astype(float).reshape(2,9,4,32,16).mean(-1))
