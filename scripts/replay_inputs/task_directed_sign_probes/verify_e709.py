#!/usr/bin/env python3
"""Independent exact E709 verification using line intersections and sector bits."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations
from math import lcm
import json
from pathlib import Path
import sys


P = ((1,0,1), (-1,0,1), (0,1,1), (0,-1,1))
N = ((2,0), (0,2), (1,1), (1,-1))
LINES = tuple((u, v, Q(b, 2)) for u, v in N for b in range(-3,4))
APPROACH = ((2,1),(1,2),(-1,2),(-2,1),(-2,-1),(-1,-2),(1,-2),(2,-1))
H = {"task": (2,1), "nuisance": (-1,2), "transfer": (1,2)}


def residual(line, point):
    u, v, b = line
    x, y = point
    return u*x + v*y - b


def vertices(lines):
    out = set()
    for (a,b,c),(d,e,f) in combinations(lines, 2):
        denominator = a*e-b*d
        if denominator:
            out.add((Q(c*e-b*f, denominator), Q(a*f-c*d, denominator)))
    return out


def turn(p,q,r):
    return (q[0]-p[0])*(r[1]-p[1]) - (r[0]-p[0])*(q[1]-p[1])


def hull(points):
    sequence = sorted(points)
    def part(values):
        forward = []
        for p in values:
            while len(forward) >= 2 and turn(*forward[-2:], p) <= 0:
                forward.pop()
            forward.append(p)
        return forward[:-1]
    return tuple(part(sequence)+part(reversed(sequence)))


def volume(points):
    origin, *other = hull(points)
    return sum((turn(origin, p, q) for p,q in zip(other,other[1:])), Q())/2


def projection(points, name):
    a, b = H[name]
    obs = [(a*x+b*y)/3 for x,y in points]
    return min(obs), max(obs)


def strict_signature(point):
    values = tuple(residual(line,point) for line in LINES)
    assert all(x != 0 for x in values)
    return tuple(1 if x > 0 else -1 for x in values)


def independent_cells():
    cells = defaultdict(set)
    possible = vertices((*P, *LINES))
    for vertex in possible:
        if any(residual(line,vertex) > 0 for line in P):
            continue
        for dx,dy in APPROACH:
            # Cross no first-order line with nonzero starting residual.
            step = Q(1)
            for line in (*P, *LINES):
                a,b,_ = line
                dn = a*dx+b*dy
                gap = residual(line,vertex)
                if gap and dn:
                    step = min(step, abs(gap/dn)/2)
            known = (vertex[0]+step*dx, vertex[1]+step*dy)
            if all(residual(line,known) < 0 for line in P):
                labels = strict_signature(known)
                cells[labels].add(vertex)
    assert all(volume(poly) > 0 for poly in cells.values())
    assert sum(volume(poly) for poly in cells.values()) == 4
    return dict(sorted(cells.items()))


def make_integer_support(cells):
    weights, lows, highs = [], [], []
    for poly in cells.values():
        weights.append(volume(poly))
        low, high = projection(poly, "task")
        lows.append(low)
        highs.append(high)
    area_den = lcm(*(val.denominator for val in weights))
    task_den = lcm(*(val.denominator for val in lows+highs))
    return [int(x*area_den) for x in weights], [int(x*task_den) for x in lows], [
        int(x*task_den) for x in highs], area_den, task_den


def verify_optimality(cells, report):
    weights, lows, highs, area_den, task_den = make_integer_support(cells)
    signatures = list(cells)
    splits = [sum((1<<i) for i, labels in enumerate(signatures) if labels[probe] == 1)
              for probe in range(len(LINES))]
    prior = (1<<len(cells))-1

    @cache
    def risk(mask):
        chosen = []
        while mask:
            bit = mask & -mask
            chosen.append(bit.bit_length()-1)
            mask ^= bit
        return sum(weights[i] for i in chosen), max(highs[i] for i in chosen)-min(lows[i] for i in chosen)

    @cache
    def search(mask, k, obj):
        if k == 0:
            return risk(mask)[obj], None
        options = []
        for q, filter_plus in enumerate(splits):
            plus = mask & filter_plus
            minus = mask ^ plus
            if not (plus and minus):
                continue
            m,p = search(minus,k-1,obj),search(plus,k-1,obj)
            if m is not None and p is not None:
                options.append((max(m[0],p[0]),(q,m[1],p[1])))
        return min(options, key=lambda x:(x[0],x[1][0]), default=None)

    static = [None, None]
    static_count = 0
    for schedule in combinations(range(28), 3):
        leaves = [prior]
        for q in schedule:
            match = splits[q]
            leaves = [piece for mask in leaves for piece in (mask & match, mask & ~match) if piece]
        static_count += 1
        losses = list(zip(*(risk(mask) for mask in leaves), strict=True))
        for obj in range(2):
            value = max(losses[obj]), schedule
            if static[obj] is None or value < static[obj]:
                static[obj] = value
    assert static_count == report["audit"]["static_schedules_examined"]
    for obj, name, den in ((0, "whole", area_den),(1, "task",task_den)):
        fixed_loss, fixed_schedule = static[obj]
        adaptive_loss, tree = search(prior,3,obj)
        assert list(fixed_schedule) == report["selected_policies"][f"static_{name}"]
        assert json.loads(json.dumps(tree)) == report["selected_policies"][f"adaptive_{name}"]
        for arm, value in ((f"static_{name}", fixed_loss),(f"adaptive_{name}",adaptive_loss)):
            out = report["policies"][arm]
            observed = out["worst_posterior_area"] if obj == 0 else out["readouts"]["task"]["worst_width"]
            assert Q(observed) == Q(value, den)
    return {"independent_static_schedules": static_count, "independent_adaptive_states": search.cache_info().currsize}


def replay(arm, selected, labels):
    if arm.startswith("adaptive"):
        tape = []
        while selected is not None:
            probe, low, high = selected
            sign = labels[probe]
            tape.append((probe, sign))
            selected = low if sign < 0 else high
        return tuple(tape)
    return tuple((i, labels[i]) for i in selected)


def support_polygon(path):
    constraints = list(P)
    for i, sign in path:
        constraints.append(tuple(-sign*value for value in LINES[i]))
    return {p for p in vertices(constraints) if all(residual(line,p) <= 0 for line in constraints)}


def exp_enclosure(x):
    if x < 0:
        lo, hi = exp_enclosure(-x)
        return 1/hi, 1/lo
    value = Q(1)
    acc = value
    for i in range(1,25):
        value *= x/i
        acc += value
    further = value*x/25
    return acc, acc+further/(1-x/26)


def logistic_enclosure(x):
    lo, hi = exp_enclosure(x)
    return lo/(1+lo), hi/(1+hi)


def verify_receipts(cells, report):
    checked_intervals = 0
    checked_points = 0
    for arm, result in report["policies"].items():
        selected = report["selected_policies"][arm]
        weights = defaultdict(Q)
        for signs, poly in cells.items():
            path = replay(arm,selected,signs)
            assert len(path) == (0 if arm == "default" else 3)
            assert len(set(probe for probe,_ in path)) == len(path)
            weights[path] += volume(poly)
        assert len(weights) == result["leaves"]
        cells_receipt = {tuple(map(tuple, row["decision_path"])):row for row in report["leaf_certificates"][arm]}
        assert cells_receipt.keys() == weights.keys()
        assert Q(result["mean_of_posterior_area"]) == sum(w*w/4 for w in weights.values())
        assert Q(result["worst_posterior_area"]) == max(weights.values())
        reads = {name: [] for name in H}
        for path, weight in weights.items():
            bank = cells_receipt[path]
            geom = support_polygon(path)
            assert set(hull(geom)) == {tuple(map(Q,p)) for p in bank["vertices"]}
            assert volume(geom) == weight == Q(bank["area"])
            point = tuple(map(Q,bank["world_interior"]))
            assert all(residual(line,point) < 0 for line in P)
            assert replay(arm,selected,strict_signature(point)) == path
            for name in H:
                item = bank["readouts"][name]
                lo,hi = projection(geom,name)
                assert (lo,hi) == tuple(map(Q,item["support"]))
                v1,v2 = [tuple(map(Q,v)) for v in item["extreme_vertices"]]
                assert v1 in geom and v2 in geom
                assert projection([v1],name) == (lo,lo) and projection([v2],name) == (hi,hi)
                for denominator, (l,r) in zip((16,4096), item["strict_near_ends"], strict=True):
                    a,b = tuple(map(Q,l)),tuple(map(Q,r))
                    assert all(residual(line,p) < 0 for line in P for p in (a,b))
                    assert all(replay(arm,selected,strict_signature(p)) == path for p in (a,b))
                    al,br = projection([a],name)[0],projection([b],name)[0]
                    assert lo < al < br < hi
                    for endpoint, alternate in ((v1,a), (v2,b)):
                        coordinate = next(k for k in (0,1) if endpoint[k] != point[k])
                        dose = (alternate[coordinate]-endpoint[coordinate])/(point[coordinate]-endpoint[coordinate])
                        assert 0 < dose <= Q(1, denominator)
                        assert alternate == tuple(v+dose*(m-v) for v,m in zip(endpoint,point,strict=True))
                    checked_points += 2
                ll,lu = logistic_enclosure(lo)
                hl,hu = logistic_enclosure(hi)
                reads[name].append((weight,hi-lo,hl-lu,hu-ll))
                checked_intervals += 1
        for name, values in reads.items():
            observed = result["readouts"][name]
            assert Q(observed["mean_width"]) == sum(w*width/4 for w,width,_,_ in values)
            assert Q(observed["worst_width"]) == max(width for _,width,_,_ in values)
            for pos, value in enumerate((sum(w*l/4 for w,_,l,_ in values),sum(w*u/4 for w,_,_,u in values))):
                assert (Q(observed["logistic_mean"][pos]) <= value if pos == 0
                        else value <= Q(observed["logistic_mean"][pos]))
            for pos, value in enumerate((max(l for _,_,l,_ in values), max(u for _,_,_,u in values))):
                assert (Q(observed["logistic_worst"][pos]) <= value if pos == 0
                        else value <= Q(observed["logistic_worst"][pos]))
    return checked_intervals,checked_points


def main(path):
    report = json.loads(Path(path).read_bytes())
    cells = independent_cells()
    assert len(cells) == report["audit"]["arrangement_cells"]
    expected = verify_optimality(cells,report)
    supports,points = verify_receipts(cells,report)
    print(json.dumps({"status":"passed-independent-exact-replay","arrangement_cells":len(cells),
                      "sharp_support_intervals_verified":supports,
                      "strict_near_witness_points_verified":points,
                      "outward_write_interval_method":"independent-positive-series-tail",
                      **expected},sort_keys=True,separators=(",",":")))


if __name__ == "__main__":
    main(sys.argv[1])
