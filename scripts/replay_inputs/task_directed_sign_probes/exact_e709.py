#!/usr/bin/env python3
"""Exact matched schedules and verification for the E709 generated assay."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path


PROSPECT_SHA = "88fc22f341ef32d46f9c0ea704d3d3f5f41c491f0e24ad232d46d358b0eabb6b"
NORMALS = ((Q(1), Q(0)), (Q(0), Q(1)), (Q(1, 2), Q(1, 2)), (Q(1, 2), Q(-1, 2)))
MENU = tuple((normal, Q(i, 4)) for normal in NORMALS for i in range(-3, 4))
READOUTS = {"task": (Q(2, 3), Q(1, 3)), "nuisance": (Q(-1, 3), Q(2, 3)),
            "transfer": (Q(1, 3), Q(2, 3))}
PRIOR = tuple((Q(x), Q(y)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
BUDGET = 3
A = 32


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def area(poly):
    return sum((a[0]*b[1]-a[1]*b[0] for a, b in zip(poly, (*poly[1:], poly[0]))), Q())/2


def canonical_polygon(points):
    ordered = []
    for p in points:
        if not ordered or p != ordered[-1]:
            ordered.append(p)
    if len(ordered) > 1 and ordered[0] == ordered[-1]:
        ordered.pop()
    if len(ordered) < 3:
        return ()
    strict = [p for i, p in enumerate(ordered) if cross(ordered[i-1], p, ordered[(i+1)%len(ordered)]) != 0]
    if len(strict) < 3:
        return ()
    start = strict.index(min(strict))
    return tuple(strict[start:]+strict[:start])


def clip(poly, values, sign):
    clipped = []
    for p, q, fp, fq in zip(poly, (*poly[1:], poly[0]), values, (*values[1:], values[0]), strict=True):
        if sign*fp >= 0:
            clipped.append(p)
        if fp*fq < 0:
            weight = fp/(fp-fq)
            clipped.append(tuple(x+weight*(y-x) for x, y in zip(p, q, strict=True)))
    return canonical_polygon(clipped)


@cache
def split(poly, probe):
    normal, threshold = MENU[probe]
    residuals = tuple(dot(normal, point)-threshold for point in poly)
    if min(residuals) >= 0:
        return None, poly
    if max(residuals) <= 0:
        return poly, None
    minus = clip(poly, residuals, -1)
    plus = clip(poly, residuals, 1)
    assert minus and plus
    return minus, plus


@cache
def support(poly, direction):
    ordered = [(dot(direction, p), p) for p in poly]
    return min(ordered), max(ordered)


@cache
def objective(poly, mode):
    if mode == "whole":
        return area(poly)
    low, high = support(poly, READOUTS["task"])
    return high[0]-low[0]


def static_leaves(schedule):
    leaves = [PRIOR]
    for probe in schedule:
        leaves = [child for parent in leaves for child in split(parent, probe) if child is not None]
    return leaves


def search_static():
    minima = {}
    examined = 0
    for schedule in combinations(range(len(MENU)), BUDGET):
        leaves = static_leaves(schedule)
        examined += 1
        for mode in ("whole", "task"):
            candidate = max(objective(poly, mode) for poly in leaves), schedule
            if mode not in minima or candidate < minima[mode]:
                minima[mode] = candidate
    assert examined == math.comb(len(MENU), BUDGET)
    return minima, examined


@cache
def search_adaptive(poly, steps, mode):
    if steps == 0:
        return objective(poly, mode), None
    best = None
    for which in range(len(MENU)):
        lower, upper = split(poly, which)
        if lower is None or upper is None:
            continue
        a = search_adaptive(lower, steps-1, mode)
        b = search_adaptive(upper, steps-1, mode)
        if a is None or b is None:
            continue
        risk = max(a[0], b[0])
        if best is None or (risk, which) < (best[0], best[1][0]):
            best = risk, (which, a[1], b[1])
    return best


def full_arrangement():
    states = [((), PRIOR)]
    for index in range(len(MENU)):
        states = [(labels+(side,), child) for labels, poly in states
                  for side, child in zip((-1, 1), split(poly, index), strict=True)
                  if child is not None]
    return states


def centroid(poly):
    return tuple(sum((p[j] for p in poly), Q())/len(poly) for j in (0, 1))


def physical_pairs(probe, crossed):
    normal, cut = MENU[probe]
    xs = (Q(A), Q(-A))
    ys = (cut-A, cut+A)
    matched = (1, 0) if crossed else (0, 1)
    return tuple((i, j, xs[i], ys[j], normal) for i, j in enumerate(matched))


def inventory(probe, crossed):
    return Counter((probe, group, key, base, loading)
                   for i, j, a, b, normal in physical_pairs(probe, crossed)
                   for group, key, base, loading in (("X", i, a, normal), ("Y", j, b, (Q(), Q()))))


def check_physics():
    for index, (normal, cut) in enumerate(MENU):
        assert inventory(index, False) == inventory(index, True)
        old = tuple(b-a for _, _, a, b, _ in physical_pairs(index, False))
        new = tuple(b-a for _, _, a, b, _ in physical_pairs(index, True))
        low, high = support(PRIOR, normal)
        assert old == (cut-2*A, cut+2*A)
        assert old[0] < low[0] <= high[0] < old[1]
        assert new == (cut, cut)
    assert support(PRIOR, READOUTS["task"])[1][0]-2 < 0


def physical_signs(theta, probe, crossed):
    scores = tuple(a+dot(normal, theta)-b for _, _, a, b, normal in physical_pairs(probe, crossed))
    return tuple((value > 0)-(value < 0) for value in scores)


def signature(theta):
    labels = tuple(physical_signs(theta, i, True) for i in range(len(MENU)))
    assert all(a == b and a in (-1, 1) for a, b in labels)
    return tuple(a for a, _ in labels)


def replay_tree(tree, feedback):
    visible = []
    while tree is not None:
        probe, minus, plus = tree
        result = feedback(probe)
        assert result in (-1, 1)
        visible.append((probe, result))
        tree = minus if result == -1 else plus
    return tuple(visible)


def path_at(arm, selection, labels):
    if arm.startswith("adaptive"):
        return replay_tree(selection, labels.__getitem__)
    return tuple((probe, labels[probe]) for probe in selection)


def terminal(path):
    poly = PRIOR
    for probe, sign in path:
        poly = split(poly, probe)[(sign+1)//2]
        assert poly is not None
    return poly


def validate_physical_tape(theta, labels, path):
    selected = dict(path)
    assert len(selected) == len(path)
    for i in range(len(MENU)):
        actual = physical_signs(theta, i, i in selected)
        assert actual == ((labels[i], labels[i]) if i in selected else (1, -1))


def certified_alternative(vertex, interior, denom):
    for power in range(1, len(MENU)+2):
        dose = Q(1, denom*power)
        point = tuple((1-dose)*v+dose*m for v, m in zip(vertex, interior, strict=True))
        if all(dot(n, point) != cut for n, cut in MENU):
            return point
    raise AssertionError("too many boundaries at convex-mixture witnesses")


def logistic(x):
    """Rigorous rational enclosure of the unit-base two-group event write."""
    assert -1 <= x <= 1
    power = Q(1)
    total = Q(1)
    for j in range(1, 21):
        power = power*x/j
        total += power
    error = 3*abs(power*x/21)
    exp_low, exp_high = total-error, total+error
    assert exp_low > 0
    return exp_low/(1+exp_low), exp_high/(1+exp_high)


def format_q(values):
    return tuple(map(str, values))


def evaluate(arms, arrangement):
    report, receipt = {}, {}
    total_prior_area = area(PRIOR)
    assert sum(area(poly) for _, poly in arrangement) == total_prior_area
    assert len({labels for labels, _ in arrangement}) == len(arrangement)
    points = [(labels, cell, centroid(cell)) for labels, cell in arrangement]
    assert all(signature(point) == labels for labels, _, point in points)

    for arm, selection in arms.items():
        weights = defaultdict(Q)
        terminal_polygons = {}
        for labels, cell, point in points:
            path = path_at(arm, selection, labels)
            assert len(path) == (0 if arm == "default" else BUDGET)
            validate_physical_tape(point, labels, path)
            weights[path] += area(cell)
            if path not in terminal_polygons:
                terminal_polygons[path] = (terminal(path), point)

        output = {"leaves": len(weights), "mean_of_posterior_area": Q(), "worst_posterior_area": Q(),
                  "readouts": {name: {"mean_width": Q(), "worst_width": Q(),
                                      "logistic_mean": [Q(), Q()], "logistic_worst": [Q(), Q()]}
                               for name in READOUTS}}
        certificates = []
        for path, weight in sorted(weights.items()):
            poly, witness = terminal_polygons[path]
            assert area(poly) == weight
            output["mean_of_posterior_area"] += weight*weight/total_prior_area
            output["worst_posterior_area"] = max(output["worst_posterior_area"], weight)
            result = {"decision_path": path, "area": str(weight), "vertices": [format_q(p) for p in poly],
                      "world_interior": format_q(witness), "readouts": {}}
            for name, direction in READOUTS.items():
                lo, hi = support(poly, direction)
                width = hi[0]-lo[0]
                l_low, l_high = logistic(lo[0])
                h_low, h_high = logistic(hi[0])
                enclosure = (h_low-l_high, h_high-l_low)
                summary = output["readouts"][name]
                summary["mean_width"] += weight*width/total_prior_area
                summary["worst_width"] = max(summary["worst_width"], width)
                for i in range(2):
                    summary["logistic_mean"][i] += weight*enclosure[i]/total_prior_area
                    summary["logistic_worst"][i] = max(summary["logistic_worst"][i], enclosure[i])
                alternates = []
                for denom in (16, 4096):
                    nearest = tuple(certified_alternative(p, witness, denom) for _, p in (lo, hi))
                    assert lo[0] < dot(direction, nearest[0]) < dot(direction, nearest[1]) < hi[0]
                    for point in nearest:
                        truths = signature(point)
                        assert path_at(arm, selection, truths) == path
                        validate_physical_tape(point, truths, path)
                    alternates.append([format_q(point) for point in nearest])
                result["readouts"][name] = {"support": [str(lo[0]), str(hi[0])],
                                             "extreme_vertices": [format_q(lo[1]), format_q(hi[1])],
                                             "strict_near_ends": alternates}
            certificates.append(result)
        report[arm] = output
        receipt[arm] = certificates
    return report, receipt


def scalar_json(value):
    if isinstance(value, Q):
        return str(value)
    raise TypeError(type(value).__name__)


def run():
    prospect = Path(__file__).resolve().parent / "PROSPECTIVE_E709.md"
    assert sha256(prospect.read_bytes()).hexdigest() == PROSPECT_SHA
    check_physics()
    static, examined = search_static()
    adaptive = {mode: search_adaptive(PRIOR, BUDGET, mode) for mode in ("whole", "task")}
    assert all(tree is not None for tree in adaptive.values()), "e709-no-full-depth-adaptive-policy"
    arms = {"default": (), **{f"static_{mode}": spec[1] for mode, spec in static.items()},
            **{f"adaptive_{mode}": spec[1] for mode, spec in adaptive.items()}}
    arrangement = full_arrangement()
    output, certs = evaluate(arms, arrangement)
    for mode in ("whole", "task"):
        for design, spec in (("static", static), ("adaptive", adaptive)):
            observed = output[f"{design}_{mode}"]
            actual = (observed["worst_posterior_area"] if mode == "whole"
                      else observed["readouts"]["task"]["worst_width"])
            assert actual == spec[mode][0]
    primary_delta = output["static_whole"]["readouts"]["task"]["worst_width"] - (
        output["adaptive_task"]["readouts"]["task"]["worst_width"])
    return {
        "study": "kam-e709-task-directed-sign-probes-v1", "prospective_sha256": PROSPECT_SHA,
        "audit": {"arrangement_cells": len(arrangement), "static_schedules_examined": examined,
                  "Adaptive_DP_distinct_states": search_adaptive.cache_info().currsize,
                  "gadgets": len(MENU), "strict_comparisons_per_world_policy": 2*len(MENU),
                  "physical_key_appearances_per_world_policy": 4*len(MENU),
                  "distinct_crossed_gadgets_each_active_world_policy": BUDGET,
                  "exact_matched_key_inventory_and_label_feedback_only": True,
                  "high_gap_held_order_fixed_over_prior": True},
        "scope": "exact_generated_uniform_area_worlds_and_continuum_worst",
        "selected_policies": arms,
        "task_worst_width_reduction_static_whole_minus_adaptive_task": primary_delta,
        "policies": output,
        "leaf_certificates": certs,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":"), default=scalar_json))
