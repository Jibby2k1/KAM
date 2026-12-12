import numpy as np,json
v={i-2:bytes(ord(c)-256 for c in s) for s,i in json.load(open('../xbyte-neural-v1/stream.json'))['model']['vocab'].items() if i>=2}
z=[]
for side in [0,2]:
 for seed in range(31501,31510):
  with np.load(f'receipts/pair{side}_{seed}.npz') as a:
   z.append([[a[arm+o+'tokens'] for arm in ['dot','radial']] for o in '01'])
g=np.diff(np.array(z).reshape(2,9,2,2,8,-1).mean((1,2)),axis=0)[0]
counts=[]
for s in ['fit','held']:
 x=np.load('../xradial-scale-v1/news'+s+'.npy')[:16384,1:]
 counts.append(np.bincount(x.ravel(),minlength=2046))
for i,n in enumerate([234,48,2048,1522,2048,2048,4096,4096]):
 y=g[:,i]*1000/(n*150)
 print(i,[(v[j],*[int(t[j]) for t in counts],y[:,j].round(1).tolist()) for j in np.argsort(-np.abs(y.mean(0)))[:5]])
