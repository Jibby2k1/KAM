"""Rational, independent generated checks of interpolation and fit matching."""
from fractions import Fraction as Q
from itertools import product
import json
from random import Random

from equalize_e618 import ARMS, differences, exact_mix, metrics, nearest_sqrt_ratio, plan


def triple(n):
    v=float(n)
    return {"lower":v,"point":v,"upper":v,"lower_hex":v.hex(),"upper_hex":v.hex()}


def independent(raw, dose, support, exclusive):
    left=[Q(a)+dose*(b-a) for a,b in zip(raw[0],raw[2],strict=True)]
    right=[Q(a)+dose*(b-a) for a,b in zip(raw[1],raw[3],strict=True)]
    a,b=exclusive
    pairs=list(product(a,b))
    raw_wins=all(left[i]>left[j] and right[j]>right[i] for i,j in pairs)
    direction=all(left[i]-right[i]>left[j]-right[j] for i,j in pairs)
    def ahead(row, i):
        return sum((value,-j)>(row[i],-i) for j,value in enumerate(row))
    memberships=[sum(ahead(row,i)<5 for i in labels)
                 for row, labels in zip((left,right), support, strict=True)]
    complete=[n==len(labels) for n, labels in zip(memberships,support,strict=True)]
    return raw_wins,direction,sum(complete),all(complete)


def main():
    fixture={key:triple(value) for key,value in zip(ARMS,[1,4,16,0.25],strict=True)}
    fit={"per_arm":{arm:{"product_energy":v,"same_inventory_joint_energy":v} for arm,v in fixture.items()}}
    matched=plan(fit)
    a=matched["product_energy/directional"]
    assert [Q(a[x]["multiplier_exact"]) for x in ARMS]==[1,Q(1,2),Q(1,4),2]
    checks=0
    for ticks in (8,16,1<<20):
        for lo in (0,1,16,27):
            midpoint=Q(2*lo+1,2*ticks)
            assert nearest_sqrt_ratio(midpoint**2,ticks)==Q(lo,ticks)
            assert nearest_sqrt_ratio(midpoint**2+Q(1,(32*ticks)**2),ticks)==Q(lo+1,ticks)
            checks+=2
    invalid={"per_arm":{arm:dict(row) for arm,row in fit["per_arm"].items()}}
    invalid["per_arm"]["ordinary"]["product_energy"]={**triple(4),"lower_hex":4.01.hex()}
    try: plan(invalid)
    except ValueError as e: assert str(e)=="e618-positive-exact-energy-enclosure"
    else: raise AssertionError("swapped energy lower admitted")
    rng=Random(618012)
    dosage=[Q(0),Q(1,4),Q(1),Q(3,2),Q(19)]
    pairs=0
    for _ in range(410):
        width=rng.randrange(6,17)
        rows=tuple(tuple(rng.randrange(-4,5) for i in range(width)) for j in range(4))
        select=rng.sample(range(width),4)
        supports=(set(select[:2]),set(select[2:]))
        for d in dosage:
            v=metrics(rows,d,supports,supports)
            independent_stats=independent(rows,d,supports,supports)
            assert tuple(v[x] for x in ("raw_strict","direction","endpoint_complete_at_five","both_complete_at_five"))==independent_stats
            mixed=exact_mix(rows,d)
            assert len(mixed[0])==len(mixed[1])==width
            assert all(cell.denominator==1 for cell in map(Q,mixed[0]))
            assert v["direction"] or not v["raw_strict"]
            assert differences([v],[v])["direction"]["net_success_count"]==0
            pairs+=1
    tie_all=((1,)*7,)*4
    test=metrics(tie_all,Q(1),({0,4},{1,6}),({0,4},{1,6}))
    assert test["endpoint_complete_at_five"]==1 and test["endpoint_cutoff_ties"]==2
    assert test["direction_bottleneck_tie"] is True and test["raw_bottleneck_tie"] is True
    print(json.dumps({"generated_only": True,"independent_rational_pair_dose_checks":pairs,
        "exact_half_tick_checks":checks,"fixed_public_tie_case":True,"bad_outward_receipt_stopped":True},
        sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
