"""Independent partition checks using direct list averages."""
from math import log,fsum
from random import Random
rng = Random(15151)
def prob(w):
    return [v/fsum(w) for v in w]
def smooth(p,g):
    return [fsum(p[j] for j,x in enumerate(g) if x==a)/g.count(a) for a in g]
def kl(p,q):
    return fsum(x*log(x/y) for x,y in zip(p,q))
def h(p):
    return -fsum(x*log(x) for x in p)
def check(p,g,c):
    u,v=smooth(p,g),smooth(p,c)
    w=[rng.randint(1,10000) for _ in range(max(g)+1)]
    q=prob([w[i] for i in g])
    near(h(u)-h(p),kl(p,u))
    near(kl(p,q),kl(p,u)+kl(u,q))
    near(kl(p,v),kl(p,u)+kl(u,v))
    near(kl(u,v),h(v)-h(u))
    near(fsum(u),1)
    near(max(abs(a-b) for a,b in zip(smooth(u,g),u)),0)
    for a in set(g):
        near(fsum(x for x,y in zip(p,g) if y==a),fsum(x for x,y in zip(u,g) if y==a))
    assert kl(u,v)>-1e-14 and kl(u,q)>-1e-14
errors=[]
def near(x,y):
    errors.append(abs(x-y))
    assert errors[-1]<1e-13
p=[.5,.24,.06,.12,.08]
g=[0,1,1,2,2]
c=[0,1,1,1,1]
check(p,g,c)
u,v=smooth(p,g),smooth(p,c)
print("KL to coarse, KL to fine, KL fine to coarse",kl(p,v),kl(p,u),kl(u,v))
for i in range(3000):
    n=rng.randint(1,33)
    k=rng.randint(1,n+2)
    p=prob([rng.randint(1,10000) for _ in range(n)])
    g=[rng.randrange(k) for _ in p]
    merge=[rng.randrange(4) for _ in range(k)]
    check(p,g,[merge[x] for x in g])
print("3000 generated partitions plus worked example.",len(errors),"checks. Maximum error",max(errors))
