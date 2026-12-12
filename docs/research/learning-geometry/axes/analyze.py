import numpy as np, sys, csv
from pathlib import Path
from study import R,T
arms='supervised positive negative sham true corrected'.split()
def interval(y,z):
    m=y.mean()
    e=z*y.std(ddof=1)/np.sqrt(len(y))
    return m,m-e,m+e
def load(path):
    files=[np.load(Path(path)/f'shard{i}.npz') for i in range(4)]
    x=np.concatenate([f['x'] for f in files],axis=-1)
    assert x.shape==(9,4,9,6,1024) and np.isfinite(x).all()
    return x
if __name__=='__main__':
    x=load(sys.argv[1])
    with open('metrics.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['rho','update','arm','metric','mean','lo','hi'])
        for i,r in enumerate(R):
            for j,t in enumerate(T):
                for a,name in enumerate(arms):
                    for k,m in enumerate(['degrees','leakage','native','stretch','gain']):
                        y=x[i,j,k+5,a] if k<4 else x[i,j,8,0]-x[i,j,8,a]
                        w.writerow([r,t,name,m,*interval(y,1.96)])
    with open('primary.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['rho','first','minus','mean','lo','hi'])
        for i,r in enumerate(R):
            pairs=[(0,1)]
            if not r: pairs.append((1,3))
            if abs(r)==.9:
                informed=1 if r>0 else 2
                pairs.extend([(a,informed) for a in (5,3-informed,3)])
            for a,b in pairs:
                w.writerow([r,arms[a],arms[b],*interval(x[i,-1,8,a]-x[i,-1,8,b],3.1)])
