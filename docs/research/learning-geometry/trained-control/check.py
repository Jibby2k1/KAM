"""Independent enumeration in exact rational arithmetic, using actual reference lookups."""
import random
from fractions import Fraction as Q

rng = random.Random(141)
def lookup(z, i, j):
    return z[2*i+j]
def anchor(z, k):
    a, b = divmod(k, 2)
    return [lookup(z, i, b) + lookup(z, a, j) - lookup(z, a, b)
            for i in range(2) for j in range(2)]
def mix(z, w):
    return [sum(t*x for t, x in zip(column, w))
            for column in zip(*(anchor(z, k) for k in range(4)))]
def loss(z, y, v=(1,)*4):
    return sum(a*(b-c)**2 for a, b, c in zip(v, z, y))
def contrast(z):
    return z[0]-z[1]-z[2]+z[3]
def bary(x):
    return [v/sum(x) for v in x]
def draw():
    return [Q(rng.randint(-9,9),rng.randint(1,7)) for _ in range(4)]
def weight():
    return bary([Q(rng.randint(1,9)) for _ in range(4)])

for _ in range(1024):
    z, v, w = draw(), weight(), weight()
    D = contrast(z)
    b = mix(z, w)
    p = mix(z, [Q(1,4)]*4)
    r = mix(z, [Q(1,2),0,0,Q(1,2)])
    assert contrast(b) == contrast(p) == 0
    assert loss(z, p) == D**2/4
    assert loss(z, b) == D**2*sum(c*c for c in w)
    assert loss(z, r) == D**2/2
    assert all(loss(z, anchor(z, i)) == D**2 for i in range(4))
    a,b1,c,_d=draw()
    y=[a,b1,c,b1+c-a]
    assert loss(z,y) == loss(z,p)+loss(p,y)
    opt = mix(z, bary([1/k for k in v[::-1]]))
    assert loss(z,opt,v) == D**2/sum(1/k for k in v)
    assert loss(z,y,v) == loss(z,opt,v)+loss(opt,y,v)
print('1024 exact rational cases passed. Four direct anchor lookups, mixed cost, uniform and unequal-weight projections.')
