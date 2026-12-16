"""Independent direct enumeration with full normalized vectors, including true class."""
from collections import defaultdict
from itertools import permutations
from math import exp, log, fsum
from random import Random

rng = Random(315)
tests = defaultdict(int)
errors = defaultdict(float)

def near(k,a,b):
    tests[k] += 1
    errors[k] = max(errors[k],abs(a-b))
    if abs(a-b) > 2e-12:
        raise ArithmeticError((k,a,b))

def normalize(weights):
    total = fsum(weights)
    return [x/total for x in weights]

def softmax(z):
    return normalize([exp(x-max(z)) for x in z])

def ce(p,q):
    return -fsum(x*log(y) for x,y in zip(p,q))

def kl(p,q):
    return fsum(x*log(x/y) for x,y in zip(p,q))

def teacher(m,p):
    return [1-m] + [m*x for x in p]

def permutation_test(n,exhaust=False):
    p = normalize([rng.randint(1,10000) for _ in range(n)])
    m = rng.uniform(.001,.999)
    t = teacher(m,p)
    s = teacher(m,[1/n]*n)
    logits = [rng.uniform(-4,4) for _ in t]
    q = softmax(logits)
    near("total",fsum(t),1)
    near("KL uniform",kl(t,s),m*(log(n)-ce(p,p)))
    near("entropy cost",kl(t,s),ce(s,s)-ce(t,t))
    order = list(range(n))
    rng.shuffle(order)
    shuffled = teacher(m,[p[i] for i in order])
    near("entropy shuffle",ce(shuffled,shuffled),ce(t,t))
    near("CE difference",ce(shuffled,q)-ce(t,q),
         m*fsum((p[i]-p[k])*logits[i+1] for i,k in enumerate(order)))
    # Cross-entropy before and after explicit logit moves, without analytic gradients.
    base = ce(shuffled,q)-ce(s,q)
    slope = []
    step = 0.25
    for i in range(n+1):
        moved = logits.copy()
        moved[i] += step
        r = softmax(moved)
        d = ((ce(shuffled,r)-ce(s,r))-base)/step
        slope.append(d)
        near("slope", d, s[i]-shuffled[i])
    near("squared slopes",fsum(x*x for x in slope),m*m*(fsum(x*x for x in p)-1/n))
    if n>1:
        i,j = rng.sample(list(range(n)),2)
        alt = t.copy()
        alt[i+1],alt[j+1] = alt[j+1],alt[i+1]
        near("swap",ce(alt,q)-ce(t,q),m*(p[i]-p[j])*(logits[i+1]-logits[j+1]))
    # Full permutation average for small cases, balanced cyclic family for large ones.
    family = permutations(p) if exhaust else (p[k:]+p[:k] for k in range(n))
    losses,divs = [],[]
    for u in family:
        tr = teacher(m,u)
        losses.append(ce(tr,q))
        divs.append(kl(tr,q))
    near("average CE",fsum(losses)/len(losses),ce(s,q))
    near("average KL",fsum(divs)/len(divs),kl(s,q)+kl(t,s))
    return len(losses)

if __name__ == "__main__":
    count=0
    for n in (1,2,3,4,5,6,7,8,15,31):
        for i in range(100):
            count += permutation_test(n,exhaust=(i==0 and n<=8))
    print(f"1000 randomized cases, {count} balanced assignments")
    for key in sorted(tests):
        print(f"{key:20}{tests[key]:5}   max absolute error {errors[key]:.3g}")
    t=[.6,.3,.1]
    swap=[.6,.1,.3]
    for gap in (-2,0,2):
        q=softmax([1,gap/2,-gap/2])
        print(f"gap {gap:+}: swapped minus original CE = {ce(swap,q)-ce(t,q):+.6f}")
        near("toy",ce(swap,q)-ce(t,q),.2*gap)
