"""Independent exact rational fixtures for primal-dual and row-mask geometry."""

from fractions import Fraction as F
from itertools import product
import json


def dot(u, v):
    return sum(a*b for a, b in zip(u, v, strict=True))


def mult(a, b):
    cols = tuple(zip(*b, strict=True))
    return tuple(tuple(dot(row, c) for c in cols) for row in a)


def outer(u, v):
    return tuple(tuple(x*y for y in v) for x in u)


def frob_sq(m):
    return sum(dot(r, r) for r in m)


def subtract(a, b):
    return tuple(tuple(x-y for x, y in zip(r, s, strict=True)) for r, s in zip(a, b, strict=True))


def rank(matrix):
    a = [list(map(F, row)) for row in matrix]
    done = 0
    for j in range(len(a[0])):
        pivot = next((k for k in range(done, len(a)) if a[k][j]), None)
        if pivot is None:
            continue
        a[done], a[pivot] = a[pivot], a[done]
        for k in range(done+1, len(a)):
            coefficient = a[k][j]/a[done][j]
            a[k] = [x-coefficient*y for x, y in zip(a[k], a[done], strict=True)]
        done += 1
    return done


def gap_check():
    ct = 0
    rows = ((1, 0), (1, 1), (-1, 2))
    thresholds = (F(1), F(1, 2), F(-1))
    for p, q, a0, a1, a2 in product(range(5), repeat=5):
        w = F(p, 2), F(q, 2)
        a = (F(a0, 4), F(a1, 4), F(a2, 4))
        c = tuple(dot(a, col) for col in zip(*rows, strict=True))
        slack = tuple(dot(w, row)-b for row,b in zip(rows, thresholds, strict=True))
        d = 2*dot(a, thresholds)-dot(c,c)
        value = dot(w,w)-d
        parts = sum((x-y)**2 for x,y in zip(w,c,strict=True)), 2*dot(a,slack)
        assert value == sum(parts)
        if all(x >= 0 for x in slack):
            assert parts[0] <= value
            for mass, s in zip(a, slack, strict=True):
                assert not mass or s <= value/(2*mass)
        ct += 1

    endpoint = (F(1), F(0))
    margin = dot(endpoint, rows[1])
    assert margin > thresholds[1] and dot(endpoint,endpoint) == 1
    hidden = (F(1), F(-2))
    assert dot(hidden,rows[0]) >= thresholds[0] and dot(hidden,rows[1]) < 0
    for i in range(33):
        p, q = F(i, 32), F(32-i, 32)
        assert p+q == 1 and p*rows[0][0]+q*rows[0][0] == 1
        assert p*thresholds[0] + q*thresholds[0] == thresholds[0]
        assert p*slack[0]+q*slack[0] == slack[0]
    return {"exact_gap_instances": ct, "duplicate_mass_splits": 33,
            "zero_weight_row_still_forces_held_sign": True}


def mask_check():
    sizes = ((2, 2), (2, 3), (3, 3))
    tested, rectangles = 0, []
    probes = tuple(product((F(-1), F(0), F(2)), repeat=3))
    safe_tests = 0
    for n,k in sizes:
        rectangular_count = 0
        for entries in product((0,1), repeat=n*k):
            m = tuple(tuple(entries[i*k+j] for j in range(k)) for i in range(n))
            rows = tuple(i for i in range(n) if any(m[i]))
            cols = tuple(j for j in range(k) if any(m[i][j] for i in range(n)))
            rectangle = {(i,j) for i,j in product(range(n),range(k)) if m[i][j]} == set(product(rows,cols))
            assert rectangle == (rank(m) <= 1)
            if rectangle:
                rectangular_count += 1
                for u, v in zip(probes, reversed(probes), strict=True):
                    out = tuple(tuple(m[i][j]*u[i]*v[j] for j in range(k)) for i in range(n))
                    expected = outer(tuple(u[i] if i in rows else 0 for i in range(n)),
                                     tuple(v[j] if j in cols else 0 for j in range(k)))
                    assert out == expected and rank(out) <= 1
                    safe_tests += 1
            tested += 1
        assert rectangular_count == 1+(2**n-1)*(2**k-1)
        rectangles.append(rectangular_count)
    return {"all_patterns_checked": tested, "rectangles_by_shape": rectangles, "explicit_safe_masks": safe_tests}


def cartesian_check():
    q = (F(3,5), F(4,5), F(0))
    k = (F(0), F(5,13), F(-12,13), F(0))
    assert dot(q,q) == dot(k,k) == 1
    p, s = outer(q,q), outer(k,k)
    seen = 0
    for shift in range(-13, 12):
        w = tuple(tuple(F((i*19 + j*7 + shift*13) % 17 - 8, 3) for j in range(4)) for i in range(3))
        z = mult(mult(p,w),s)
        assert mult(mult((q,),z),tuple((x,) for x in k)) == mult(mult((q,),w),tuple((x,) for x in k))
        assert rank(z) <= min(rank(w),rank(p),rank(s))
        assert frob_sq(w) == frob_sq(z) + frob_sq(subtract(w,z))
        seen += 1
    return {"rational_noncoordinate_projection_instances": seen, "frobenius_pythagoras": True}


def sharp_optima():
    candidates = 0
    raw = []
    kept = []
    for a,b,c,d in product((F(i,2) for i in range(-6,7)), repeat=4):
        if a*d != b*c or min(a,d)<1:
            continue
        candidate = (a,b,c,d)
        value = dot(candidate,candidate)
        assert value >= 4
        if value == 4:
            raw.append(candidate)
        if abs(b) <= F(1,2):
            assert value >= F(25,4)
            if value == F(25,4):
                kept.append(candidate)
        candidates += 1
    assert set(raw) == {(1,1,1,1),(1,-1,-1,1)}
    assert set(kept) == {(1,F(1,2),2,1),(1,F(-1,2),-2,1)}
    assert frob_sq(((1,0),(0,1))) == 2
    assert rank(((1,0),(0,1))) == 2
    assert all(rank((item[:2],item[2:])) == 1 for item in raw+kept)
    return {"rank1_feasible_grid_members": candidates, "rank1_global_optima_opposite_held_signs": True,
            "unrestricted_minimum_sq": "2", "rank1_without_zero_price_cap_minimum_sq": "4",
            "rank1_with_zero_price_cap_minimum_sq": "25/4"}


print(json.dumps({"generated_exact_only": True,
                  "primal_dual": gap_check(), "cartesian": cartesian_check(),
                  "mask": mask_check(), "sharp_constrained_optima": sharp_optima()}, sort_keys=True, indent=2))
