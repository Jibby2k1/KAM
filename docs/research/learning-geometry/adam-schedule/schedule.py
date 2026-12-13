"""Data-independent factors. Rows O (ordinary), G (online), R (reverse), C (constant), I (identity)."""
import numpy as np
from math import sqrt,fsum
def schedule(e,block=32):
    assert 1<e and block>=3
    a,b=.0196,.95
    def g(i):
        v=1-b**(e+i)
        return sqrt(v/(v-(1-a)*b**(i+1)*(1-b**(e-1))))
    pulse=[g(i) for i in range(1,block)]
    rms=sqrt(fsum(v*v for v in pulse)/len(pulse))
    out=np.ones((5,block),dtype=np.float64)
    out[1:,1:]=[pulse,pulse[::-1],[rms]*len(pulse),[1.]*len(pulse)]
    return out
