"""Exhaustive finite binary laws. No model, dataset, RNG, or held outcomes."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from pathlib import Path
import json

def D(x):
    return Decimal(x.numerator) / Decimal(x.denominator)

def check(rows):
    """Each row gives coarse ID, mass, true probability, old prediction, new prediction."""
    assert sum(w for _,w,*_ in rows) == 1
    mass, true, old = {}, {}, {}
    for z,w,p,q,r in rows:
        assert w >= 0 and all(0 <= v <= 1 for v in [p,q,r])
        assert old.setdefault(z,q) == q
        mass[z] = mass.get(z,0)+w
        true[z] = true.get(z,0)+w*p
    pi = {z:Q(true[z],w) if w else Q(0) for z,w in mass.items()}
    kl = lambda x,y: sum(D(a)*(D(a)/D(b)).ln() for a,b in [(x,y),(1-x,1-y)] if a)
    def score(idx, brier):
        res = 0
        for row in rows:
            z,w,p,q,r = row
            v = [pi[z],p,q,r][idx]
            for y,s in [(1,w*p),(0,w*(1-p))]:
                if s:
                    a = v if y else 1-v
                    if not a:
                        raise ValueError("Forecast assigns zero to a possible outcome")
                    res += s*(y-v)**2 if brier else -D(s)*D(a).ln()
        return res
    pop = [(z,w,p,q,r) for z,w,p,q,r in rows if w]
    coarse = [(w,pi[z],old[z]) for z,w in mass.items() if w]
    og, fg = [score(i,False)-score(i+1,False) for i in [0,2]]
    info = sum(D(w)*kl(p,pi[z]) for z,w,p,q,r in pop)
    cr = sum(D(w)*kl(a,q) for w,a,q in coarse)
    fr = sum(D(w)*kl(p,r) for z,w,p,q,r in pop)
    binfo = sum(w*(p-pi[z])**2 for z,w,p,q,r in pop)
    bcr = sum(w*(a-q)**2 for w,a,q in coarse)
    bfr = sum(w*(p-r)**2 for z,w,p,q,r in pop)
    bog, bfg = [score(i,True)-score(i+1,True) for i in [0,2]]
    assert (bog,bfg) == (binfo, binfo+bcr-bfr)
    assert abs(og-info) < Decimal("1e-63") and abs(fg-info-cr+fr) < Decimal("1e-63")
    upper = 0
    for z,w,p,q,r in pop:
        if pi[z] in [0,1]:
            assert p == pi[z]
        else:
            upper += w*(p-pi[z])**2/(pi[z]*(1-pi[z]))
    assert D(binfo) <= info <= D(upper)
    assert (info==0) == all(p==pi[z] for z,w,p,q,r in pop)
    return dict(rows=[[z,*map(str,x)] for z,*x in rows],
                coarse_law={z:str(p) for z,p in pi.items()},
                nats={k:str(+x) for k,x in dict(information=info,old_regret=cr,
                      new_regret=fr,gain=fg).items()},
                brier={k:str(x) for k,x in dict(dispersion=binfo,old_regret=bcr,
                      new_regret=bfr,gain=bfg).items()},
                chi_square_upper_nats=str(upper))

h,l,u = Q(1,2), Q(1,4), Q(3,4)
laws = {
    "calibration_only":[("A",h,h,l,h),("A",h,h,l,h)],
    "useful_features":[("A",h,Q(1,5),h,l),("A",h,Q(4,5),h,u)],
    "reversed_features":[("A",h,Q(1,5),h,u),("A",h,Q(4,5),h,l)],
    "mixed_support":[("A",l,0,0,0),("A",0,1,0,0),("B",l,1,1,1),
                     ("C",Q(1,8),0,h,l),("C",Q(3,8),1,h,u),("D",0,0,h,h)],
}
if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 72
        values = {name:check(rows) for name,rows in laws.items()}
        try:
            check([("A",Q(1),h,0,h)])
        except ValueError:
            pass
        else:
            raise AssertionError("Support violation accepted")
        assert D(Q(0)) == Decimal(values["calibration_only"]["nats"]["information"])
        assert values["useful_features"]["nats"]["information"] == values["reversed_features"]["nats"]["information"]
        assert Decimal(values["reversed_features"]["nats"]["gain"]) < 0
        assert Decimal(values["useful_features"]["nats"]["gain"]) > 0
        out = Path(__file__).with_name("NESTED_FIXTURE.json")
        out.write_text(json.dumps(values, indent=2)+"\n")
        for name,d in values.items():
            print(name, *[f"{Decimal(val)*1000:+.3f}" for val in d["nats"].values()])
