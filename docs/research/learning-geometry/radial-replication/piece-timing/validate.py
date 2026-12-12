import numpy as np
from pathlib import Path
for path in sorted(Path('.').glob('*-controls.npy')):
 v=np.load(path)
 now,lag=v[0],v[3]
 assert not lag[:,0].any() and (lag[:,1:]==now[:,:-1]).all()
 q=now[:,-1].astype(int)
 assert np.array_equal(q,now.sum(1)-lag.sum(1))
 assert np.array_equal(q,(now&~lag).sum(1)-(lag&~now).sum(1))
 print(path,len(now),'prefixes checked against both identities')
