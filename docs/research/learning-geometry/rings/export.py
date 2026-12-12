import json,numpy as np
from rings import *
d=np.load('fits.npz');me=np.load('eval.npz');m=np.load('mechanism.npz')
s=me['metric'];results={}
for i,n in enumerate(panels):
 results[n]=dict(reference=me['ref'][i,5].mean(0).tolist(),bound=me['bound'][i,5].mean(),methods={})
 for j,arm in enumerate(methods):
  results[n]['methods'][arm]={b:s[i,:,j,k].mean(1).tolist() for k,b in enumerate(names)}
p=d["path"][:,:,:,0][:,[1,3,4]]
demo=dict(steps=steps,coeffs=p.tolist(),loss=s[0,:,[1,3,4],:,0,0].transpose(1,0,2).tolist(),points=np.column_stack([d['X'][0,:,1:3],d['y'][0]]).tolist())
Path('demo.json').write_text(json.dumps(demo,separators=(',',':'),allow_nan=False))
Path('summary.json').write_text(json.dumps(dict(steps=steps,metrics=['nll','excess','signedMargin','signError','probabilityMAE','ece10','angularVariance'],panels=results),indent=1,allow_nan=False)+'\n')
