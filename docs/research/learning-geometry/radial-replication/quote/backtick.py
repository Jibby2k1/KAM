import numpy as np
from pathlib import Path
a=[]
for i in range(27):
 with np.load(Path('receipts')/f'pair{i//9}_{31501+i%9}.npz') as r:
  for o in '01':a.append([r[k+o+'tokens'] for k in ['dot','radial']])
t=np.array(a).reshape(3,18,2,8,2046).mean(1)
n=np.array([234,48,2048,1522,2048,2048,4096,4096])
d=(t[0]-t[2])*1000/(n[None,:,None]*150)
print('backtick',d[:,:,96].round(2),'other',(d.sum(2)-d[:,:,96]).round(2))
for p in ['code','numpy']:
 x=np.load(p+'.npy')
 g=np.load('../xradial-'+('penalty' if p=='code' else 'numpy')+'-v1/cluster.npy')
 c=np.bincount(g,weights=(x[:,1:]==96).sum(1))
 print(p,int(c.sum()),(c>0).sum(),c.max())
