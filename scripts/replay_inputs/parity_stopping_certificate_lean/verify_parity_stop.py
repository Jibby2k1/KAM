"""Independent generated exact-rational fixtures for E359."""
from fractions import Fraction as F
from itertools import product
from random import Random
import json

CANDIDATES = range(3)
SIGNS = tuple(product((-1, 1), repeat=3))


def select(values):
    top = sorted(values)[-1]
    return next(i for i, s in enumerate(values) if s == top)


def strict_select(values):
    peak = max(values)
    active = [i for i in CANDIDATES if values[i] == peak]
    return active[0] if len(active) == 1 else None


def canonical_guard(proxy, radii, winner):
    return all((proxy[winner] - proxy[r] >= radii[winner] + radii[r]) if winner < r
               else (proxy[winner] - proxy[r] > radii[winner] + radii[r])
               for r in CANDIDATES if r != winner)


def strict_guard(proxy, radii, winner):
    return all(proxy[winner] - proxy[r] > radii[winner] + radii[r]
               for r in CANDIDATES if r != winner)


def exhaustive_box_grid():
    checked, strict_stops, canonical_stops = 0, 0, 0
    for proxy in product(tuple(F(i) for i in range(-2,3)),repeat=3):
        for radii in product((F(0),F(1,2),F(1)),repeat=3):
            corners = list(set(tuple(p+d*s for p,d,s in zip(proxy,radii,signs)) for signs in SIGNS))
            canonical = {select(c) for c in corners}
            strict = {strict_select(c) for c in corners}
            for winner in CANDIDATES:
                a, b = canonical_guard(proxy,radii,winner),strict_guard(proxy,radii,winner)
                assert a == (canonical == {winner}) and b == (strict == {winner})
                checked += 1
                strict_stops += b
                canonical_stops += a
    return checked, strict_stops, canonical_stops


def vscore(seen, predicted, offsets, errors, weights):
    return tuple(seen[i]+sum(w*(p[i]+k+e[i]) for w,p,k,e in zip(weights,predicted,offsets,errors))
                 for i in CANDIDATES)


def weighted_layout_grid():
    rng = Random(359354)
    checked = comparisons = interior_checks = refinement = 0
    has_unseen = 0
    for it in range(192):
        k = it%4
        has_unseen += bool(k)
        weights = tuple(F(rng.randint(0,3),6) for _ in range(k))
        radii = [tuple(F(rng.randint(0,5),4) for i in CANDIDATES) for _ in range(k)]
        seen = tuple(F(rng.randint(-8,8),4) for i in CANDIDATES)
        predicted = [tuple(F(rng.randint(-8,8),4) for i in CANDIDATES) for _ in range(k)]
        offsets = tuple(F(rng.randint(-25,25),8) for _ in range(k))
        proxy = vscore(seen,predicted,(0,)*k,[(0,0,0)]*k,weights)
        envelope = tuple(sum(w*r[i] for w,r in zip(weights,radii)) for i in CANDIDATES)
        corners = [tuple(tuple(b*s for b,s in zip(rad,q)) for rad,q in zip(radii,comb))
                   for comb in product(SIGNS,repeat=k)]
        scores = [vscore(seen,predicted,offsets,e,weights) for e in corners]
        shared = sum(w*x for w,x in zip(weights,offsets))
        for winner in CANDIDATES:
            ok = canonical_guard(proxy,envelope,winner)
            strict_ok = strict_guard(proxy,envelope,winner)
            assert ok == all(select(x)==winner for x in scores)
            assert strict_ok == all(strict_select(x)==winner for x in scores)
            adverse = [tuple(-rad if i==winner else rad for i,rad in enumerate(shape)) for shape in radii]
            witness = vscore(seen,predicted,offsets,adverse,weights)
            for rival in CANDIDATES:
                if rival == winner:
                    continue
                minimum=min(x[winner]-x[rival] for x in scores)
                assert minimum == proxy[winner]-proxy[rival]-envelope[winner]-envelope[rival]
                assert minimum == witness[winner]-witness[rival]
                comparisons += 1
        desired = tuple(b*F(rng.randint(-7,7),7) for b in envelope)
        lift = [tuple(F(desired[i],envelope[i])*rad[i] if envelope[i] else F(0) for i in CANDIDATES)
                for rad in radii]
        assert all(abs(e) <= rho for errors, radii_v in zip(lift,radii) for e,rho in zip(errors,radii_v))
        assert vscore(seen,predicted,offsets,lift,weights) == tuple(p+shared+e for p,e in zip(proxy,desired))
        interior_checks += 1
        if k:
            first = lift[0]
            new_proxy = tuple(proxy[i]+weights[0]*first[i] for i in CANDIDATES)
            narrowed = tuple(envelope[i]-weights[0]*radii[0][i] for i in CANDIDATES)
            assert all(abs(x-p)+b_new <= b_old for x,p,b_new,b_old in zip(new_proxy,proxy,narrowed,envelope))
            old_w = select(proxy)
            if canonical_guard(proxy,envelope,old_w):
                assert canonical_guard(new_proxy,narrowed,old_w)
                refinement += 1
        checked += len(scores)
    return checked,has_unseen,comparisons,interior_checks,refinement


def direct_parity_grid():
    rng = Random(359126)
    checked=0
    for _ in range(512):
        obs,guess = [[F(rng.randint(-16,16),8) for i in CANDIDATES] for j in range(2)]
        radius=tuple(F(rng.randint(0,12),8) for i in CANDIDATES)
        proxy = [F(o+g,2) for o,g in zip(obs,guess)]
        for w in CANDIDATES:
            others=[i for i in CANDIDATES if i!=w]
            guard = all((radius[r]/2 <= proxy[w]-proxy[r]) if w<r
                        else (radius[r]/2 < proxy[w]-proxy[r]) for r in others)
            scenarios=[]
            for signs in product((-1,1),repeat=2):
                error={i:a*radius[i] for i,a in zip(others,signs)}
                actual=[F(a+b+error.get(i,0),2) for i,(a,b) in enumerate(zip(obs,guess))]
                scenarios.append(select(actual)==w)
            assert guard == all(scenarios)
            checked += 1
    return checked


def sharp_tie_and_refinement_limits():
    later_proxy=(F(2),F(0),F(-20))
    earlier_proxy=(F(0),F(2),F(-20))
    b=(F(1),F(1),F(0))
    assert canonical_guard(later_proxy,b,0) and not strict_guard(later_proxy,b,0)
    assert not canonical_guard(earlier_proxy,b,1)
    assert select((1,1,-20))==0
    # Correlated common shifts are harmless even when a joint independent-box certificate fails.
    correlated=(F(1),F(0),F(-20))
    assert not canonical_guard(correlated,b,0)
    assert all(select(tuple(x+q for x in correlated))==0 for q in (-1,0,1))
    # A smaller radius alone cannot rescue arbitrary recentering.
    old=(F(2),F(0),F(-20))
    new=(F(-1),F(0),F(-20))
    assert strict_guard(old,(F(1,2),)*3,0)
    assert not canonical_guard(new,(F(1,4),)*3,0)


def main():
    n,s,c=exhaustive_box_grid()
    weighted,unseen,comparisons,realized,refined=weighted_layout_grid()
    parity=direct_parity_grid()
    sharp_tie_and_refinement_limits()
    print(json.dumps({"coordinate_box_winner_cases":n,"coordinate_box_strict_successes":s,
      "coordinate_box_canonical_successes":c,"weighted_layout_corner_tables":weighted,
      "weighted_panels_with_unseen_layouts":unseen,"simultaneously_sharp_margins_checked":comparisons,
      "combined_box_interior_constructions":realized,"safe_stage_refinements":refined,
      "direct_unseen_half_weight_cases":parity,"tie_correlation_and_recentering_counterexamples_checked":True,
      "native_rows_used":0},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
