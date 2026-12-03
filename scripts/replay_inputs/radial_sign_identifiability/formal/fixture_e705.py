"""Independent exact rational checks in the positive odds coordinate."""

from fractions import Fraction as Q
from itertools import product
import json
import math
import random


def version(observations):
    lower,upper=[],[]
    within=True
    for winner,winner_x,loser,loser_x in observations:
        if winner_x==loser_x:
            within &= winner>loser
        elif winner_x:
            lower.append(loser/winner)
        else:
            upper.append(winner/loser)
    return within,max(lower,default=None),min(upper,default=None)


def strict(observations, odds):
    return all(w * (odds if wx else 1) > l * (odds if lx else 1)
               for w,wx,l,lx in observations)


def fits(card, odds):
    within,lower,upper=card
    return within and (lower is None or odds>lower) and (upper is None or odds<upper)


def mass(odds,zx,zy):
    return odds*zx/(odds*zx+zy)


def held_read(odds, x, y):
    all_items=[(odds*w,v) for w,v in x]+y
    z=sum(w for w,_ in all_items)
    return sum(w*v for w,v in all_items)/z


def stable_logistic(z):
    if z>=0:
        return 1/(1+math.exp(-z))
    e=math.exp(z)
    return e/(1+e)


def stable_gap(a,b):
    return -math.expm1(a-b)*stable_logistic(-a)*stable_logistic(b)


def main():
    rng=random.Random(705019)

    def val(n=12):
        return Q(rng.randint(1,n),rng.randint(1,n))

    count_signs=0
    count_probes=0
    strips={0:0,1:0,2:0}
    for _ in range(448):
        panel=[(val(),rng.choice((False,True)),val(),rng.choice((False,True)))
               for _ in range(rng.randint(0,15))]
        card=version(panel)
        _,low,high=card
        tests=[val() for _ in range(64)] + [w for w in (low,high) if w is not None]
        for o in tests:
            assert strict(panel,o)==fits(card,o)
            count_signs+=1
        for w,wx,l,lx in panel:
            if wx!=lx:
                cut=l/w if wx else w/l
                assert w*(cut if wx else 1)==l*(cut if lx else 1)
                assert not strict([(w,wx,l,lx)],cut)
                assert (strict([(w,wx,l,lx)],2*cut),strict([(w,wx,l,lx)],cut/2))==(wx,lx)

        # Generated held geometry has arbitrary positive bases and signed fixed values.
        l,h=sorted((val(),val()))
        if l==h:
            h+=Q(1,7)
        mode=rng.randrange(4)
        l=None if mode&1 else l
        h=None if mode&2 else h
        strips[int(l is not None)+int(h is not None)]+=1
        bx=[(val(),val()-val()) for _ in range(rng.randint(1,15))]
        by=[(val(),val()-val()) for _ in range(rng.randint(1,15))]
        zx,zy=sum(w for w,_ in bx),sum(w for w,_ in by)
        mx,my=(sum(w*v for w,v in bank)/z for bank,z in ((bx,zx),(by,zy)))
        pl,pu=0 if l is None else mass(l,zx,zy),1 if h is None else mass(h,zx,zy)
        assert pl<pu
        span=(pu-pl)*abs(mx-my)
        for epsilon in (Q(1,4),Q(1,9),Q(1,100),Q(1,10000)):
            p,q=pl+epsilon*(pu-pl),pu-epsilon*(pu-pl)
            o1,o2=(w*zy/((1-w)*zx) for w in (p,q))
            assert fits((True,l,h),o1) and fits((True,l,h),o2)
            assert mass(o1,zx,zy)==p and mass(o2,zx,zy)==q
            r1,r2=held_read(o1,bx,by),held_read(o2,bx,by)
            assert r1==p*mx+(1-p)*my and r2==q*mx+(1-q)*my
            assert abs(r2-r1)==(1-2*epsilon)*span
            count_probes+=2

    of=(Q(1,2),Q(2))
    observed=[(Q(4),True,Q(1),False),(Q(4),False,Q(1),True)]
    assert version(observed)==(True,Q(1,4),Q(4))
    assert all(strict(observed,o) for o in of)
    same=[mass(o,4,1) for o in of]
    reversal=[mass(o,1,1) for o in of]
    assert same==[Q(2,3),Q(8,9)] and same[1]-same[0]==Q(2,9)
    assert reversal==[Q(1,3),Q(2,3)]
    assert [mass(o,1,1) for o in (Q(1,4),Q(4))]==[Q(1,5),Q(4,5)]

    near=50.0+1e-12
    assert stable_logistic(near)-stable_logistic(50.0)==0.0
    assert 1e-34<stable_gap(50.0,near)<3e-34
    assert stable_gap(-1000.0,1000.0)==1.0
    for a,b in ((-8.0,-1.0),(-1.0,3.0),(0.5,2.0)):
        assert math.isclose(stable_gap(a,b),stable_logistic(b)-stable_logistic(a),rel_tol=1e-14)

    print(json.dumps({"study":"kam-e705-radial-sign-identifiability-v1",
                      "generated_panels":448,"exact_observation_probes":count_signs,
                      "sharp_held_endpoint_probes":count_probes,
                      "held_geometry_by_finite_bound_count":strips,
                      "strict_observations_bound_odds_open":["1/4","4"],
                      "same_observed_and_held_winner_indicator_writes":list(map(str,same)),
                      "same_observed_winners_held_order_reversal_writes":list(map(str,reversal)),
                      "equal_base_held_open_identification_interval":["1/5","4/5"],
                      "stable_tail_width_recovered":True},sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
