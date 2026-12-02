"""Independent combinatorial, exact-rational and numeric E354 fixtures."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
from random import Random

import numpy as np

import e354_readout as a


def displayed(original, order):
    return [original[int(j)] for j in order]


def check_subsets():
    all_layouts = tuple("".join(order) for order in permutations("012"))
    assert set(all_layouts) == set(a.ALL)
    for proposed, parity in ((a.EVEN, 0), (a.ODD, 1)):
        assert all(sum(x > y for x, y in combinations(order, 2)) % 2 == parity for order in proposed)

    def is_exactly_balanced(views):
        return all(tuple(sum(view.index(str(w)) == s for view in views) for s in range(3)) == (len(views)//3,)*3
                   and len(views) % 3 == 0 for w in range(3))
    for size in (1, 2):
        assert not any(is_exactly_balanced(view) for view in product(all_layouts, repeat=size))
    balanced = {frozenset(part) for part in combinations(all_layouts, 3) if is_exactly_balanced(part)}
    assert balanced == {frozenset(a.EVEN), frozenset(a.ODD)}
    return len(balanced)


def check_additivity(rng):
    for _ in range(512):
        c, b = [[F(rng.randint(-120, 120), 8) for i in range(3)] for j in range(2)]
        changes = [F(rng.randint(-120, 120), 8) for i in a.ALL]
        encoded = {}
        for index, order in enumerate(a.ALL):
            encoded[order] = [float(c[int(candidate)] + b[slot] + changes[index])
                              for slot, candidate in enumerate(order)]
        reduced = a.exact_row(encoded)
        for l, r in permutations(range(3), 2):
            assert reduced["center"][l] - reduced["center"][r] == c[l] - c[r]
            assert reduced["residual"][l] == reduced["residual"][r]
        assert reduced["ties"]["six"] == tuple(j for j, v in enumerate(c) if v == max(c))
        assert reduced["ties"]["even"] == reduced["ties"]["odd"] == reduced["ties"]["six"]


def direct_vote(scores):
    indices = [index for index, value in enumerate(scores) if value == sorted(scores)[-1]]
    return min(indices), tuple(indices)


def check_full_factorial():
    strict_canonical_counts = {"both": 0, "even_only": 0, "odd_only": 0, "neither": 0, "tied_center": 0}
    for scores in product((-1, 0, 1, 2), repeat=6):
        ev = scores[:3]
        od = scores[3:]
        tables = {form: displayed(ev if form in a.EVEN else od, form) for form in a.ALL}
        out = a.exact_row(tables)
        w, full_ties = direct_vote(tuple(x + y for x, y in zip(ev, od)))
        e_win, e_ties = direct_vote(ev)
        o_win, o_ties = direct_vote(od)
        assert out["ties"] == {"even": e_ties, "odd": o_ties, "six": full_ties}
        assert out["strict_joint"] == (len(e_ties) == len(o_ties) == 1 and w == e_win == o_win)
        assert out["canonical_joint"] == (w == o_win == e_win)
        if len(full_ties) != 1:
            strict_canonical_counts["tied_center"] += 1
        elif e_ties == o_ties == (w,):
            strict_canonical_counts["both"] += 1
        elif e_ties == (w,):
            strict_canonical_counts["even_only"] += 1
        elif o_ties == (w,):
            strict_canonical_counts["odd_only"] += 1
        else:
            strict_canonical_counts["neither"] += 1
    return strict_canonical_counts


def check_reversal_and_numeric_tie():
    cases = {"even": (3, 4, 0), "odd": (3, 0, 4)}
    sample = {p: displayed(cases["even" if p in a.EVEN else "odd"], p) for p in a.ALL}
    out = a.exact_row(sample)
    assert out["ties"] == {"six": (0,), "even": (1,), "odd": (2,)}
    assert not out["strict_joint"]
    e = [(-2**55, 0, -2), (0, -2**55, -2), (0, -1, -2**57)]
    o = [(0, 0, 0)] * 3
    encoded = {p: displayed(scores, p) for p, scores in zip((*a.EVEN, *a.ODD), (*e, *o))}
    exact = a.exact_row(encoded)
    _, tie = a.float_readouts({p: [v] for p, v in encoded.items()})
    assert exact["ties"]["even"] != tuple(np.flatnonzero(tie["even"][0]))
    assert len(exact["ties"]["even"]) == 1 and np.sum(tie["even"][0]) == 2
    try:
        a.exact_row({**encoded, "012": [False, float("nan"), 0]})
    except ValueError as exc:
        assert str(exc) == "nonfinite_or_non_numeric_displayed_score"
    else:
        raise AssertionError("nonfinite or Boolean values accepted")


def check_bootstrap_and_gates():
    groups = (88, 18, 88, 111, 18, 18, 24)
    panel = np.array([[1,0], [0,0], [1,0], [1,0], [0,0], [-1,0], [0,0]], dtype=float)
    pt, draws = a.matched_group_bootstrap(panel, groups, draws=512, seed=354350, chunk=31)
    g = []
    members = {}
    for row, label in enumerate(groups):
        if label not in members:
            members[label] = []
            g.append(label)
        members[label].append(row)
    sampled = np.random.default_rng(354350).integers(0, len(g), (512, len(g)))
    for j, picked in enumerate(sampled):
        rows = [q for index in picked for q in members[g[index]]]
        np.testing.assert_array_equal(draws[j], panel[rows].mean(axis=0))
    np.testing.assert_array_equal(pt, panel.mean(axis=0))
    flat = np.zeros((len(groups), 2)) + [1, -1]
    _, resamples = a.matched_group_bootstrap(flat, groups, draws=64)
    assert (resamples == [1, -1]).all()
    valid = {(slot, k): (0.98, 0.97, 0.999, -0.009, 0.009) for slot in range(7) for k in a.TRIPLES}
    assert a.joint_gate(valid, numeric_invariants_pass=True)[0]
    assert not a.joint_gate(valid, numeric_invariants_pass=False)[0]
    last = (6, "odd")
    for bad in ((0.9799, 0.97, 0.99, -0.009, 0.009), (0.98, 0.9699, 0.99, -0.009, 0.009),
                (0.98, 0.97, 0.99, -0.01, 0.009), (0.98, 0.97, 0.99, -0.009, 0.01)):
        assert not a.joint_gate({**valid, last: bad}, numeric_invariants_pass=True)[0]


def main():
    balanced = check_subsets()
    check_additivity(Random(354350))
    cells = check_full_factorial()
    check_reversal_and_numeric_tie()
    check_bootstrap_and_gates()
    print(json.dumps({
        "balanced_distinct_triples_among_twenty": balanced, "additive_dyadic_fixtures": 512,
        "full_three_way_margin_factorial_cases": sum(cells.values()), "strict_coverage_partition": cells,
        "generated_float64_exact_tie_disagreement_detected": True,
        "cluster_bootstrap_draws_independently_checked": 512, "all_fourteen_gates_needed": True,
        "native_rows_used": 0,
    }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
