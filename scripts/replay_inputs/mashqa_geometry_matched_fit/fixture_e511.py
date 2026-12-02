"""Generated-only checks for matched quotas, conditional lift novelty and its limits."""

from fractions import Fraction as F
from hashlib import sha256
import json

import numpy as np


RIDGE = F(1, 1024)


def stable_hash(domain, item):
    return sha256(f"kam-e511-{domain}-v1\0{item}".encode()).digest()


def quotas(capacity, slots):
    total = sum(capacity.values())
    if not 0 <= slots <= total:
        raise ValueError("insufficient-fixed-stratum-capacity")
    breakdown = {k: divmod(slots * c, total) for k, c in capacity.items()}
    plan = {k: v[0] for k, v in breakdown.items()}
    residual = slots - sum(plan.values())
    preference = sorted(capacity, key=lambda k: (-breakdown[k][1], stable_hash("quota", k)))
    for k in preference[:residual]:
        plan[k] += 1
    assert sum(plan.values()) == slots and all(0 <= plan[k] <= capacity[k] for k in plan)
    return plan


def fsum_square(values):
    return sum(x * x for x in values.ravel().tolist())


def exact_projection_fixture():
    basis = np.eye(3, dtype=object)
    e0, e1, e2 = basis
    p0 = np.diag(np.array([1, 1, 0], dtype=object))
    u = e0 + e2
    v = e1
    z = np.outer(u, v)
    z_parallel = np.outer(p0 @ u, v)
    subspace = [np.outer(e0, e0), np.outer(e1, e1)]

    def project(z_):
        return sum((w * int(np.sum(z_ * w)) for w in subspace), np.zeros((3, 3), dtype=object))

    row_part = fsum_square(u - p0 @ u) * fsum_square(v)
    within_part = fsum_square(z_parallel - project(z_parallel))
    full = fsum_square(z - project(z))
    assert (full, row_part, within_part) == (2, 1, 1)
    same_row = np.outer(e0, e1)
    assert fsum_square(e0 - p0 @ e0) == 0
    assert fsum_square(same_row - project(same_row)) == 1
    gauge = np.diag(np.array([1, 1, 0], dtype=object))
    w_plus, w_minus = gauge + same_row, gauge - same_row
    observed = [tuple(int(np.sum(w * feature)) for feature in subspace) for w in (w_plus, w_minus)]
    held_signed = [int(np.sum(w * same_row)) for w in (w_plus, w_minus)]
    assert observed[0] == observed[1] == (1, 1) and held_signed == [1, -1]
    return {"exact_example_total_novelty": full, "row_novelty": row_part,
            "within_represented_row_lift_novelty": within_part,
            "held_gap_when_training_gaps_agree": held_signed}


def centroid_fixture():
    left = [F(1), F(3)]
    right = [F(-1), F(2)]
    gaps = [a - b for a in left for b in right]
    centroid = sum(left) / len(left) - sum(right) / len(right)
    assert centroid == sum(gaps) / len(gaps) == F(3, 2)
    assert min(gaps) == -1
    a = [(F(1), F(0)), (F(-1), F(0))]
    b = [(F(0), F(1)), (F(0), F(-1))]
    assert [sum(t) for t in zip(*a, strict=True)] == [0, 0]
    assert [sum(t) for t in zip(*b, strict=True)] == [0, 0]
    pairs = {tuple(xi - yi for xi, yi in zip(x, y, strict=True)) for x in a for y in b}
    assert len(pairs) == 4 and (0, 0) not in pairs
    return {"centroid_gap": str(centroid), "minimum_gap": str(min(gaps)),
            "nonzero_cross_pairs_with_zero_centroid": len(pairs)}


def direct_residual(gram, anchor, probe):
    cov = gram[np.ix_(anchor, anchor)]
    cross = gram[np.ix_(anchor, probe)]
    kernel = gram[np.ix_(probe, probe)]
    return kernel - cross.T @ np.linalg.solve(cov + float(RIDGE) * np.eye(len(anchor)), cross)


def allocate(gram, *, anchor, pool, strata, plan, arms, audit):
    chosen = []
    remaining = plan.copy()
    score = direct_residual(gram, anchor, pool)
    max_independent_error = 0.
    for _ in range(sum(plan.values())):
        diag = np.diag(score)
        eligible = [j for j, i in enumerate(pool) if i not in chosen and remaining[strata[i]] > 0]
        if arms == "hash":
            best = min(eligible, key=lambda j: stable_hash("selection", pool[j]))
        else:
            best = min(eligible, key=lambda j: (-int(np.rint(diag[j] * (2 ** 30))), stable_hash("selection", pool[j])))
        sampled = direct_residual(gram, anchor + chosen, [pool[best]])[0, 0]
        max_independent_error = max(max_independent_error, abs(float(diag[best]) - float(sampled)))
        vector = score[:, best].copy()
        score -= np.outer(vector, vector) / (float(RIDGE) + score[best, best])
        chosen.append(pool[best])
        remaining[strata[pool[best]]] -= 1
    assert not set(chosen) & set(audit)
    assert len(set(chosen)) == sum(plan.values()) and all(n == 0 for n in remaining.values())
    assert max_independent_error < 1e-11
    return chosen, max_independent_error


def matched_selection_fixture():
    x = np.array([[1., 0.], [0., 1.], [1., 0.], [1., 0.], [0., 1.], [0., 1.], [1., 0.], [0., 1.]])
    # The fixed generated IDs make hash select the two already measured interactions.
    y = np.array([[1., 0.], [0., 1.], [0., 1.], [1., 0.], [1., 0.], [0., 1.], [0., 1.], [1., 0.]])
    gram = (x @ x.T) * (y @ y.T)
    lift = np.stack([np.outer(a, b).ravel() for a, b in zip(x, y, strict=True)])
    assert np.array_equal(gram, lift @ lift.T)
    signed = lift * np.array([1, -1, 1, -1, 1, -1, 1, -1])[:, None]
    assert np.allclose(np.diag(direct_residual(gram, [0, 1], [2, 3])),
                       np.diag(direct_residual(signed @ signed.T, [0, 1], [2, 3])))
    anchor, pool, audit = [0, 1], [2, 3, 4, 5], [6, 7]
    strata = {2: "A", 3: "A", 4: "B", 5: "B"}
    plan = quotas({"A": 1, "B": 1, "singleton": 0}, 2)
    try:
        quotas({"A": 1, "B": 1}, 3)
    except ValueError as exc:
        assert str(exc) == "insufficient-fixed-stratum-capacity"
    else:
        raise AssertionError("unreachable quota was accepted")
    assert quotas({"A": 3, "B": 2, "C": 1}, 3)["A"] in (1, 2)
    sources = {}
    for arm, metric in (("hash", gram), ("row", x @ x.T), ("lift", gram)):
        selected, error = allocate(metric, anchor=anchor, pool=pool, strata=strata, plan=plan, arms=arm, audit=audit)
        sources[arm] = {"selection": selected,
                        "query_residual": float(np.diag(direct_residual(x @ x.T, anchor + selected, audit)).mean()),
                        "lift_residual": float(np.diag(direct_residual(gram, anchor + selected, audit)).mean()),
                        "max_independent_selected_pivot_error": error}
    assert set(sources["lift"]["selection"]) == {2, 4} and set(sources["hash"]["selection"]) == {3, 5}
    assert sources["hash"]["lift_residual"] > sources["lift"]["lift_residual"] + 0.02
    assert sources["hash"]["query_residual"] == sources["lift"]["query_residual"]
    assert sources["row"]["query_residual"] == sources["lift"]["query_residual"]
    return sources


def main():
    summary = {"study": "kam-e511-synthetic-checks-v1", "generated_only": True,
               "orthogonal_decomposition": exact_projection_fixture(),
               "centroid_limit": centroid_fixture(), "matched_quota_and_selection": matched_selection_fixture(),
               "passed": True}
    print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
