import numpy as np
from pathlib import Path
def mix(a,b):return np.log(2)-np.logaddexp(-a,-b)
r=np.random.default_rng(6320)
p=r.uniform(.0001,.9999,size=(512,150,2))
w=np.full((len(p),2),.5);cost=np.zeros(len(p))
for pt in p.transpose(1,0,2):
 pred=(w*pt).sum(1)
 cost-=np.log(pred)
 w=w*pt/pred[:,None]
np.testing.assert_allclose(cost,mix(*(-np.log(p).sum(1)).T),atol=1e-11,rtol=0)
print('512 sequential checks passed')
a=[]
for seed in range(31501,31510):
 with np.load(Path('receipts')/f'pair0_{seed}.npz') as z:
  for o in '01':a.append([z[arm+o][:,[0,2]] for arm in ('dot','radial')])
a=np.array(a)*150
m=mix(a[...,0],a[...,1])
regret=m-a.min(-1)
assert regret.min()>-1e-10 and regret.max()<np.log(2)+1e-10
print('Document fits',regret.size,regret.min(),regret.max())
pos=0
for line in Path('identity.log').read_text().splitlines()[1:]:
 key,count,_,_,label=line.split()
 end=pos+int(count)//150
 gain=(a[:,:,pos:end,0]-m[:,:,pos:end]).mean((0,2))*1000/150
 raw=(a[:,:,pos:end,0]-a[:,:,pos:end,1]).mean((0,2))*1000/150
 print(key,'mixture',gain.round(3),'log Z', (float(label)-raw).round(3))
 pos=end
assert pos==a.shape[2]
