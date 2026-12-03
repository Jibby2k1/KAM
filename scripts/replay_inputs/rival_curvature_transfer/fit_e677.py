"""Fit-only schedule selection with exhaustive exact-interval diagnostics."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

from common_e677 import (
    AXIS, CAPS, COMMON, CURVATURE, GADGETS, METHODS, PANEL_COUNT, ROLES, STUDY,
    TOLERANCE, ZERO, add, canonical, digest, dot, draw, mul_mat, norm_sq, outer,
    point, radial_projection, radial_solve_distance, require, scale, solve_mat,
    stage, sub, sum_intervals, trust_region,
)


IDS = tuple(range(GADGETS))
SPLITS = tuple(combinations(IDS, GADGETS//2))
ROW = ((0, 0, 1), (1, 3, 2))
COLUMN = ((0, 0, 2), (1, 3, 1))


def gadgets(panel):
    directions = []
    jitter = (2, 2, 2, 2) if panel < 6 else (-1, -1, 4, 4)
    for i, (base, beta) in enumerate(zip((8, 12, 16, 20), jitter, strict=True)):
        z = base + draw("fit", panel, i, "z") % 3
        x = beta*z + draw("fit", panel, i, "x") % 3 - 1
        h = (F(x, 1024), F(z, 1024))
        directions.extend((h, scale(-1, h)))
    return directions


def complement(roster):
    return tuple(i for i in IDS if i not in roster)


def sum_vec(vectors):
    result = ZERO
    for vector in vectors:
        result = add(result, vector)
    return result


def sum_mat(matrices):
    a, b, c = F(0), F(0), F(0)
    for x, y, z in matrices:
        a, b, c = a+x, b+y, c+z
    return a, b, c


def weighted_edges(h):
    e = (F(1, 1024), F(-1, 1024))
    cells = (ZERO, sub(scale(-1, h), e), sub(h, e), ZERO)
    queries = ((1, 1), (-1, -1))
    require(all(
        sorted(edge[k] for edge in ROW) == sorted(edge[k] for edge in COLUMN)
        for k in range(3)
    ) and cells[1] != cells[2] and ROW != COLUMN, "fit gadget marginal mismatch")
    rows = []
    for layout in (ROW, COLUMN):
        feats = []
        for q, g, n in layout:
            contrast = sub(cells[g], cells[n])
            feats.append(tuple(d*x for d, x in zip(queries[q], contrast, strict=True)))
        rows.append(feats)
    return rows


def reconstruct_objective(directions, common, hess):
    gadget_outer = []
    for h in directions:
        arms = weighted_edges(h)
        actual = [
            (scale(F(1, 2), sum_vec(arm)), tuple(x/2 for x in sum_mat(map(outer, arm))))
            for arm in arms
        ]
        e = (F(1, 1024), F(-1, 1024))
        expected_h = sum_mat((outer(h), outer(e)))
        require(actual == [(h, expected_h), (scale(-1, h), expected_h)],
                "fit edge quadratic mismatch")
        gadget_outer.append(expected_h)
    constructed = sum_mat([*gadget_outer, outer(common), (F(1, 2), F(0), F(1, 2))])
    a, b, c = (x-y for x, y in zip(hess, constructed, strict=True))
    require(a > 0, "first common anchor weight nonpositive")
    tail = c-b*b/a
    require(tail > 0, "second common anchor weight nonpositive")
    pairs = [((F(1), b/a), a), ((F(0), F(1)), tail)]
    contributions = [
        (scale(sign, feature), amount/2)
        for feature, amount in pairs for sign in (1, -1)
    ]
    require(sum_vec(scale(w, v) for v, w in contributions) == ZERO, "anchor gradient")
    recreated = sum_mat([constructed, *(tuple(w*c for c in outer(v)) for v, w in contributions)])
    require(recreated == hess, "anchor Hessian")
    h0, h1, h2 = hess
    require(h0 >= 1 and h2 >= 1 and (h0-1)*(h2-1) >= h1*h1, "spectral floor")
    return (a, tail)


def sort_projection(directions, axis):
    return tuple(sorted(sorted(IDS, key=lambda i: (-dot(axis, directions[i]), i))[:len(IDS)//2]))


def certify_enumeration(values):
    selection = max(SPLITS, key=lambda s: values[s].lo)
    ceiling_upper = max(v.hi for v in values.values())
    require(ceiling_upper - values[selection].lo <= TOLERANCE, "enumeration too uncertain")
    return selection


def regret(oracle, incumbent):
    gap = oracle.minus(incumbent)
    # The finite maximum also upper-bounds the lower-scheduled competitor.
    from common_e677 import Interval
    return Interval(max(F(0), gap.lo), max(F(0), gap.hi))


def score_condition(panel, directions, common, hess, r, names):
    d = {
        roster: add(common, sum_vec(scale(1 if i in roster else -1, h)
                                   for i, h in enumerate(directions)))
        for roster in SPLITS
    }
    require(all(add(d[s], d[complement(s)]) == scale(2, common) for s in SPLITS),
            "common descent mismatch")
    initial = {s: radial_projection(d[s], r) for s in SPLITS}
    normalized = {s: initial[s][1].minus(initial[complement(s)][1]) for s in SPLITS}

    solved = {}
    for s in SPLITS:
        if s not in solved:
            solved[s] = trust_region(hess, d[s], r)
            opposite = complement(s)
            if common == ZERO:
                f = solved[s]
                from common_e677 import Solution
                solved[opposite] = Solution(f.lower_lambda, f.upper_lambda, scale(-1, f.center), f.error)
    contrasts = {s: solved[s].value(AXIS).minus(solved[complement(s)].value(AXIS)) for s in SPLITS}
    winners = {
        "gradient": sort_projection(directions, AXIS),
        "normalized": certify_enumeration(normalized),
        "inverse": sort_projection(directions, solve_mat(hess, AXIS)),
        "hash": tuple(sorted(sorted(IDS, key=lambda i: (draw("hash", panel, i, "schedule"), i))[:4])),
        "fitted-oracle": certify_enumeration(contrasts),
    }
    if names[2] == "wide":
        require(not any(fit.active for fit in solved.values()), "wide cap was unexpectedly active")
        require(regret(contrasts[winners["fitted-oracle"]], contrasts[winners["inverse"]]).hi == 0,
                "inverse selector must attain unconstrained ceiling")
    raw_oracle = max(dot(AXIS, sub(d[s], d[complement(s)])) for s in SPLITS)
    raw_of_gradient = dot(AXIS, sub(d[winners["gradient"]], d[complement(winners["gradient"])]))
    require(raw_oracle == raw_of_gradient, "raw sort cert")
    max_lower = max(v.lo for v in contrasts.values())
    max_upper = max(v.hi for v in contrasts.values())
    from common_e677 import Interval
    opt = Interval(max_lower, max_upper)

    selected = {}
    scalars = {}
    for mode in METHODS:
        s = winners[mode]
        rosters = dict(zip(ROLES, (s, complement(s)), strict=True))
        selected[mode] = {
            role: {"roster": list(m), "descent": [str(k) for k in d[m]], "fit": solved[m].wire()}
            for role, m in rosters.items()
        }
        scalar_gap = regret(opt, contrasts[s])
        inits = normalized[s]
        distances = tuple(radial_solve_distance(solved[m], initial[m]) for m in rosters.values())
        scalars[mode] = {
            "projection": contrasts[s],
            "regret": scalar_gap,
            "projection_initial_radius": inits,
            "distance_initial_to_fit": distances[0].plus(distances[1]).mul(F(1, 2)),
            "active_selected_arms": sum(solved[m].active for m in rosters.values()),
        }
    return selected, scalars, sum(f.active for f in solved.values())


def summarize(rows):
    total_rows = len(rows)
    output = {"conditions": total_rows, "active_schedules": sum(a for _, a in rows)}
    for mode in METHODS:
        values = [m[mode] for m, _ in rows]
        numeric = ("projection", "regret", "projection_initial_radius", "distance_initial_to_fit")
        method = {key: sum_intervals(v[key] for v in values).mul(F(1, total_rows)).view()
                  for key in numeric}
        method["active_selected_arms"] = sum(v["active_selected_arms"] for v in values)
        method["projected_sign_counts"] = {
            sign: sum(v["projection"].sign() == sign for v in values)
            for sign in ("negative", "positive", "zero", "uncertain")
        }
        keep = [v["regret"] for v in values]
        method["regret_certified_zero_or_le_2e_40"] = sum(r.hi <= TOLERANCE for r in keep)
        method["regret_certified_positive_gt_2e_40"] = sum(r.lo > TOLERANCE for r in keep)
        output[mode] = method
    for contrast, lhs in (("normalized_minus_gradient", "normalized"), ("inverse_minus_gradient", "inverse")):
        values = [m[lhs]["projection"].minus(m["gradient"]["projection"]) for m, _ in rows]
        output[contrast] = {"mean": sum_intervals(values).mul(F(1, total_rows)).view(),
                            "positive_gt_2e_40": sum(v.lo > TOLERANCE for v in values)}
    return output


def run_fit(output, stage_sha):
    protocol = stage(stage_sha)
    output.mkdir(mode=0o700)
    rows = []
    buckets = defaultdict(list)
    gradient_signs = {}
    for panel in range(PANEL_COUNT):
        cohort = "coherent" if panel < 6 else "competing"
        directions = gadgets(panel)
        for (cname, common), (hname, hess) in product(COMMON.items(), CURVATURE.items()):
            a, tail = reconstruct_objective(directions, common, hess)
            for rname, radius in CAPS.items():
                fields = (cname, hname, rname)
                selected, stats, active = score_condition(panel, directions, common, hess, radius, fields)
                rows.append({
                    "panel": panel, "cohort": cohort, "common": cname, "curvature": hname,
                    "cap": rname, "anchor_positive_weights": [str(a), str(tail)],
                    "selected": selected,
                })
                buckets[(cohort, *fields)].append((stats, active))
                gradient_signs[(panel, cname, hname, rname)] = stats["gradient"]["projection"].sign()
    rank_choices = {
        "study": STUDY, "status": "fit-only-schedules-sealed", "stage_sha256": stage_sha,
        "protocol_sha256": protocol, "rows": rows,
    }
    choices = canonical(rank_choices)
    (output / "choices.generated.json").write_bytes(choices)
    summarize_all = {
        "/".join(key): summarize(values)
        for key, values in sorted(buckets.items())
    }
    cap_flips = {}
    for cohort, panels in (("coherent", range(6)), ("competing", range(6, 12))):
        for c, h in product(COMMON, CURVATURE):
            cap_flips["/".join((cohort, c, h))] = sum(
                gradient_signs[(p, c, h, "tight")] == "positive"
                and gradient_signs[(p, c, h, "wide")] == "negative" for p in panels
            )
    receipt = {
        "study": STUDY, "status": "fit-only-schedules-sealed", "stage_sha256": stage_sha,
        "protocol_sha256": protocol, "choices_sha256": digest(choices), "choices_bytes": len(choices),
        "panels": PANEL_COUNT, "conditions": len(rows), "schedules_per_condition": len(SPLITS),
        "all_gadget_marginals_and_common_hessian_exact": True,
        "held_banks_generated": False, "metrics": summarize_all,
        "gradient_positive_to_negative_tight_wide": cap_flips,
    }
    payload = canonical(receipt)
    (output / "fit.safe.json").write_bytes(payload)
    print(digest(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run_fit(options.output, options.stage_sha256)
