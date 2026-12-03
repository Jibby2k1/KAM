"""Fit-reference operating points and exact complete-bank affine score comparisons."""
from collections import Counter
from fractions import Fraction as Q
from math import isqrt

ARMS = ("directional", "ordinary", "swapped", "directional_svd16")
ENERGIES = ("product_energy", "same_inventory_joint_energy")
ANCHORS = ("directional", "ordinary")
TICKS = 1 << 20
TOLERANCE = Q(1,1 << 15)


def need(condition, reason):
    if not condition:
        raise ValueError("e618-"+reason)


def enclosure(triple):
    low, high = (Q(float.fromhex(triple[key])) for key in ("lower_hex","upper_hex"))
    point = Q(triple["point"])
    need(Q(triple["lower"]) == low <= point <= high == Q(triple["upper"]) and low > 0,
         "positive-exact-energy-enclosure")
    return low, point, high


def nearest_sqrt_ratio(ratio, ticks=TICKS):
    scaled_square = ratio * ticks**2
    lo = isqrt(scaled_square.numerator // scaled_square.denominator)
    return Q(lo + (scaled_square > Q(2*lo+1,2)**2), ticks)


def plan(fit):
    result = {}
    for law in ENERGIES:
        for anchor in ANCHORS:
            a0,a,a1 = enclosure(fit["per_arm"][anchor][law])
            doses = {}
            for arm in ARMS:
                e0,e,e1 = enclosure(fit["per_arm"][arm][law])
                dose = nearest_sqrt_ratio(a/e)
                l,u = dose**2*e0/a1, dose**2*e1/a0
                need(0 < dose <= 32 and (1-TOLERANCE)**2 <= l <= u <= (1+TOLERANCE)**2,
                     "exact-outward-fit-rms-match")
                doses[arm] = {"multiplier_exact":str(dose), "squared_rms_ratio_lower_exact":str(l),
                              "squared_rms_ratio_upper_exact":str(u)}
            result[law+"/"+anchor] = doses
    return result


def exact_mix(lifted, dose):
    a,b,c,d = lifted
    y,x = dose.denominator,dose.numerator
    return (tuple(y*p+x*(q-p) for p,q in zip(a,c,strict=True)),
            tuple(y*p+x*(q-p) for p,q in zip(b,d,strict=True)))


def endpoint(scores, support):
    ranking = sorted(range(len(scores)), key=lambda i: -scores[i])
    places = [j for j,i in enumerate(ranking,1) if i in support]
    n = len(support)
    need(n>0 and len(places)==n,"complete-endpoint-support-inventory")
    matched = sum(j<=5 for j in places)
    return {"complete_at_five": matched==n, "recall_at_five": Q(matched,n),
            "average_precision":sum((Q(k,j) for k,j in enumerate(places,1)),Q(0))/n,
            "cutoff_tie": len(scores)>5 and scores[ranking[4]]==scores[ranking[5]],
            "ranking": ranking}


def metrics(lifted, dose, support, exclusive):
    f,g = exact_mix(lifted,dose)
    a,b = exclusive
    l = min(f[i] for i in a) - max(f[j] for j in b)
    r = min(g[j] for j in b) - max(g[i] for i in a)
    p = min(f[i]-g[i] for i in a) - max(f[j]-g[j] for j in b)
    ef,eg = endpoint(f,support[0]),endpoint(g,support[1])
    complete = ef["complete_at_five"] and eg["complete_at_five"]
    return {"direction":p>0,"raw_strict":l>0 and r>0, "direction_bottleneck_tie":p==0,
            "raw_bottleneck_tie":l==0 or r==0,"endpoint_complete_at_five":int(ef["complete_at_five"])+int(eg["complete_at_five"]),
            "both_complete_at_five":complete,"raw_strict_and_both_complete_at_five":l>0 and r>0 and complete,
            "endpoint_cutoff_ties":int(ef["cutoff_tie"])+int(eg["cutoff_tie"]),
            "mean_two_endpoint_recall_at_five":(ef["recall_at_five"]+eg["recall_at_five"])/2,
            "mean_two_endpoint_average_precision":(ef["average_precision"]+eg["average_precision"])/2}


def aggregate(rows):
    n=len(rows)
    sums=Counter()
    for r in rows: sums.update(r)
    result={}
    for field,count in sums.items():
        if field.startswith("mean_two"):
            result[field.removeprefix("mean_two_endpoint_")]=float(count/n)
        else:
            result[field]=int(count)
    return result


def differences(top, bottom):
    keys=("direction","raw_strict","endpoint_complete_at_five","both_complete_at_five",
          "raw_strict_and_both_complete_at_five")
    result={}
    for key in keys:
        dyads=[(x[key],y[key]) for x,y in zip(top,bottom,strict=True)]
        ups=sum(x>y for x,y in dyads)
        downs=sum(x<y for x,y in dyads)
        score=sum(x-y for x,y in dyads)
        result[key]={"paired_increase_groups":ups,"paired_decrease_groups":downs,
                     "net_success_count":score}
    return result
