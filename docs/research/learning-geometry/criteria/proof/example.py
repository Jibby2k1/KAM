"""Independent arithmetic checks. Use Python 3 with assertions enabled."""
from math import exp, fsum, log, isclose, tanh
from random import Random
import sys

if not __debug__:
    sys.exit("Run with assertions enabled")

def avg(xs):
    return fsum(xs) / len(xs)

def report(p, t):
    # The first half are hits.
    h = [int(i < len(p)//2) for i in range(len(p))]
    e = [y-q for y,q in zip(h,p)]
    v = avg([exp(-t*(a-b)**2) for a in e for b in e])
    c = avg([exp(-t*a*a) for a in e])
    nll = -avg([log(q if y else 1-q) for y,q in zip(h,p)])
    return avg(e), nll, v, -log(v), c

forecasts = [[.9,.7,.1,.3], [.2,.2,.8,.8], [.5,.5], [.9,.9]]
print('Hit probabilities at t = 100 | mean error | mean NLL | V | -log V | zero similarity')
for p in forecasts:
    e, *xs = report(p,100)
    print(p, f'{e:.8f}', *(f'{x:.10g}' for x in xs))

for t in [1, 10, 99, 100, 101, 200, 500, 1000]:
    b, w, f, d = (report(p,t) for p in forecasts)
    assert abs(b[0]) < 1e-14 and abs(w[0]) < 1e-14
    assert b[1] < w[1] and b[4] > w[4] and f[1] < d[1]
    assert isclose(f[2],d[2])
    if t >= 100:
        assert b[2] <= .4 and w[2] >= .5 and b[3] > w[3] and d[4] > f[4]
print('Eight kernel scales checked')

rng = Random(810013)
for _ in range(512):
    u = [rng.gauss(0,1) for _ in range(16)]
    p = list(range(len(u)))
    rng.shuffle(p)
    w = [rng.gauss(0,1) for _ in u]
    def read(a,b):
        return fsum(c*tanh(x) for x,c in zip(a,b))
    v = [u[i] for i in p]
    assert read(u,w) == read(v,[w[i] for i in p])
    change = fsum(c*(tanh(a)-tanh(b)) for a,b,c in zip(v,u,w))
    assert abs(read(v,w)-read(u,w)-change) < 1e-12
    a = [rng.random() for _ in u]
    a = [x/fsum(a) for x in a]
    def weighted(x,fn):
        return fsum(ai*aj*fn(xi-xj) for ai,xi in zip(a,x) for aj,xj in zip(a,x))
    second = fsum(ai*x*x for ai,x in zip(a,u))
    first = fsum(ai*x for ai,x in zip(a,u))
    assert abs(second-first**2-weighted(u,lambda x:x*x)/2) < 1e-12
    shift = rng.uniform(-2,2)
    kernel = lambda x:exp(-3*x*x)
    assert abs(weighted(u,kernel)-weighted([x+shift for x in u],kernel)) < 1e-12
    s = rng.uniform(-20,20)
    assert all(isclose(exp(s)*x/exp(s), x) for x in u)
print('512 independent channel, singleton, bias and translation examples checked')
