"""CPU check against the experiment's data-free scalar schedule."""
from pathlib import Path
from fractions import Fraction
from math import sqrt,fsum
from hashlib import sha256
import numpy as np
p=Path('schedule.py')
b=p.read_bytes()
assert sha256(b).hexdigest()=='e5152bacb424f028d4c06ed8629941437cecef8f6a67ec3a1fffe92b8b959779'
env={}
exec(compile(b,str(p),'exec'),env)
a=Fraction(49,2500);beta=Fraction(19,20)
def trace(k):
    v=1-beta**(k-1)
    w=a*v
    for j in range(32):
        v,w=[beta*z+1-beta for z in (v,w)]
        assert v==1-beta**(k+j)
        assert w==v-(1-a)*beta**(j+1)*(1-beta**(k-1))
        yield sqrt(float(v/w))
print('lag 0 theoretical only. First applied factor is lag 1.')
for k in [33,65,97]:
    t=list(trace(k))
    assert all(x>y>1 for x,y in zip(t,t[1:]))
    r=t[1:]
    rms=sqrt(fsum(x*x for x in r)/len(r))
    expected=np.ones((5,32))
    expected[1:4,1:]=[r,r[::-1],[rms]*31]
    actual=env['schedule'](k)
    np.testing.assert_allclose(expected,actual,atol=1e-14,rtol=0)
    print(k,'lags 0 1 2 4 8 16 31 and RMS',*[f'{t[j]:.6f}' for j in (0,1,2,4,8,16,31)],f'{rms:.6f}')
print('All 480 values checked. Cosine floor',2*sqrt(50/7)/(1+50/7))
