"""Independent control reconstruction by circular correlation and hypergeometric PMF."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import hypergeom
from model import decode,probability
from functools import lru_cache
@lru_cache(None)
def dist(n,h,k):
    return hypergeom.pmf(np.arange(k+1),n,h,k)
a=json.load(open('aggregate.json'))
d=Path('../xcounttransfer-union-v1')
tables=decode((d/'two1.wb').read_bytes())
for key,x in [('historical',np.load(d/'test.npz')['x']),('web',np.load('../xcountread-fresh-v2/held.npy'))]:
    p=probability(tables,*[x[:,j:j+64].astype('int64') for j in (63,64,65)])
    sums=[]
    for row,ps in zip(x,p):
        for t in range(64,128):
            pos=np.flatnonzero(row[:t]==row[t])
            ind=(row[pos+1]==row[t+1]).astype(float)
            n=pos.size;h=int(ind.sum())
            if h==0 or h==n:continue
            good=np.ones(n,bool)
            for step in range(1,4):
                mask=good&(pos>=step)&(row[pos-step]==row[t-step])
                if not mask.any():break
                good=mask
            k=int(good.sum())
            if k==n:continue
            shifts=np.rint(np.fft.ifft(np.conj(np.fft.fft(good))*np.fft.fft(ind)).real).astype(int)
            base=.7*ps[t-64]+.15*h/n
            losses=-np.log(base+.15*np.arange(k+1)/k)
            c=-np.log(base+.15*h/n)
            sums.append([c-losses[shifts[0]],losses[shifts[n//2]]-c,losses[shifts].mean()-c,dist(n,h,k)@losses-c])
    z=np.sum(sums,axis=0)*1000/p.size
    np.testing.assert_allclose(z,[a[key]['metrics'][i]['mean'] for i in ('target','half_vs_C','cyclic_noise','subset_noise')],rtol=0,atol=1e-10)
    print(key,len(sums),z,'PASS')
