"""Check finite instances by rational arithmetic and logit differences."""
from fractions import Fraction as F
from itertools import product
import json
import math
from pathlib import Path

def scores(p, C, y):
    m = sum(p[i] for i in C)
    q = [v/m if i in C else 0 for i,v in enumerate(p)]
    e = [v-w for v,w in zip(p,q)]
    c = [v-int(i==y) for i,v in enumerate(q)]
    def pair(u,v):
        return sum(a*b/w for a,b,w in zip(u,v,p))
    assert sum(e)==sum(c)==0 and pair(e,c)==0
    assert pair(e,e)==1/m-1 and pair(c,c)==1/p[y]-1/m
    for r,s in [(1,1), (F(-3,5),F(1,4)), (F(2,3),F(5,6))]:
        g=[r*a+s*b for a,b in zip(e,c)]
        assert pair(g,g)==r*r*(1/m-1) + s*s*(1/p[y]-1/m)
    return e,c

def derivative_check(p,C,y,e,c):
    def losses(j,t):
        w=[float(v)*math.exp(t*(i==j)) for i,v in enumerate(p)]
        z=sum(w[i] for i in C)
        return math.log(sum(w))-math.log(z), math.log(z)-math.log(w[y])
    h=1e-5
    return max(abs((a-b)/(2*h)-float(v[j])) for j in range(len(p))
               for a,b,v in zip(losses(j,h),losses(j,-h),(e,c)))

def main():
    n=0
    max_error=0.
    for counts in product(range(1,5),repeat=4):
        if sum(counts)!=7: continue
        p=[F(i,7) for i in counts]
        for bits in range(1,16):
            C=[i for i in range(4) if bits&(1<<i)]
            for y in C:
                e,c=scores(p,C,y)
                n+=1
                max_error=max(max_error,derivative_check(p,C,y,e,c))
    assert n==640 and max_error<1e-9
    p=[F(3,8),F(1,8),F(1,2)]
    e,c=scores(p,[0,1],1)
    out=dict(cases=n,coordinates=2*4*n,max_error=max_error,
             example=dict(probabilities=p,indices_in_class=[0,1],target_index=1,
                          event=e,conditional=c,
                          fisher_energy=[sum(a*a/w for a,w in zip(u,p)) for u in [e,c]],
                          euclidean_cross=sum(a*b for a,b in zip(e,c))),
             sharp_case=dict(cos=F(3,5),lower=F(2,5),upper=F(8,5)))
    Path(__file__).with_name("CREDIT_FIXTURE.json").write_text(
        json.dumps(out,indent=2,default=str)+"\n")
if __name__=="__main__":
    main()
