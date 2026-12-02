"""Generated-only exact arithmetic checks for E337's observable distinctions."""

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from math import gcd


SIGNS = tuple(product((-1, 1), repeat=4))
CAL = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
ASSESS = ((1, 1, 1, 1), (1, -1, 2, 2), (2, 1, 1, -1), (3, -1, -2, 1))


def average(values):
    values = tuple(values)
    return sum(values, Q(0)) / len(values)


def inner(left, right):
    return sum((x*y for x, y in zip(left, right, strict=True)), Q(0))


def power(row):
    return inner(row, row)


def walsh_sign(mask, signs):
    sign = 1
    for index, value in enumerate(signs):
        if mask & (1 << index):
            sign *= value
    return sign


def target(direction, signs):
    return tuple(Q(v * walsh_sign((3, 12)[j // 2], signs)) for j, v in enumerate(direction))


def panel(directions, encoder):
    return [(encoder(d, s), target(d, s)) for d in directions for s in SIGNS]


def population_cov(xs, ys):
    return average(x*y for x, y in zip(xs, ys, strict=True)) - average(xs)*average(ys)


def check_error_decomposition(pairs):
    for xs, ys in zip(zip(*(z for z, _ in pairs), strict=True),
                      zip(*(t for _, t in pairs), strict=True), strict=True):
        mse = average((x-y)**2 for x, y in zip(xs, ys, strict=True))
        bias_sq = (average(xs) - average(ys))**2
        assert mse == bias_sq + population_cov(xs, xs) + population_cov(ys, ys) - 2*population_cov(xs, ys)


def score(pairs, predict):
    signal = average(power(t) for _, t in pairs)
    err = average(power(tuple(a-b for a, b in zip(predict(z), t, strict=True))) for z, t in pairs)
    return 1 - err/signal


def diagonal(cal, *, nonnegative):
    xs = tuple(zip(*(z for z, _ in cal), strict=True))
    ys = tuple(zip(*(t for _, t in cal), strict=True))
    means = [(average(x), average(y)) for x, y in zip(xs, ys, strict=True)]
    slopes = []
    for x, y in zip(xs, ys, strict=True):
        var = population_cov(x, x)
        a = population_cov(x, y)/var if var else Q(0)
        slopes.append(max(Q(0), a) if nonnegative else a)
    return lambda row: tuple(my + a*(x-mx) for (mx, my), a, x in zip(means, slopes, row, strict=True))


def solve(matrix, rhs):
    rows = [list(row) + [b] for row, b in zip(matrix, rhs, strict=True)]
    for j in range(len(rows)):
        pivot = next(k for k in range(j, len(rows)) if rows[k][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        total = rows[j][j]
        rows[j] = [x/total for x in rows[j]]
        for i in range(len(rows)):
            if i != j:
                scale = rows[i][j]
                rows[i] = [a-scale*b for a, b in zip(rows[i], rows[j], strict=True)]
    return tuple(row[-1] for row in rows)


def affine(cal):
    xs = tuple(zip(*(z for z, _ in cal), strict=True))
    ys = tuple(zip(*(t for _, t in cal), strict=True))
    mu = tuple(average(x) for x in xs)
    bias = tuple(average(y) for y in ys)
    gram = tuple(tuple(population_cov(x, xx) for xx in xs) for x in xs)
    weights = tuple(solve(gram, tuple(population_cov(x, y) for x in xs)) for y in ys)
    return lambda row: tuple(b + inner(w, tuple(u-m for u, m in zip(row, mu, strict=True)))
                             for b, w in zip(bias, weights, strict=True))


def check_distinct_error_modes():
    cases = (
        ("offset_and_positive_scale", lambda t: tuple(3 + 2*x for x in t)),
        ("first_factor_sign_flip", lambda t: (-t[0], -t[1], t[2], t[3])),
        ("factor_coordinates_permuted", lambda t: (t[2], t[3], t[0], t[1])),
    )
    results = {}
    for name, transform in cases:
        enc = lambda d, s: transform(target(d, s))
        ca, ev = panel(CAL, enc), panel(ASSESS, enc)
        check_error_decomposition(ev)
        raw = score(ev, lambda z: z)
        positive = score(ev, diagonal(ca, nonnegative=True))
        signed = score(ev, diagonal(ca, nonnegative=False))
        mixed = score(ev, affine(ca))
        assert raw < 0 and mixed == 1
        results[name] = list(map(str, (raw, positive, signed, mixed)))
    assert results["offset_and_positive_scale"][1:] == ["1", "1", "1"]
    assert results["first_factor_sign_flip"][2:] == ["1", "1"]
    assert Q(results["first_factor_sign_flip"][1]) < 1
    assert results["factor_coordinates_permuted"][1:] == ["0", "0", "1"]
    return results


def walsh(encode, direction, mask):
    features = tuple(encode(direction, signs) for signs in SIGNS)
    return tuple(average(walsh_sign(mask, signs) * z for signs, z in zip(SIGNS, col, strict=True))
                 for col in zip(*features, strict=True))


def check_factor_energy_vs_covariance():
    symmetric = tuple(d for pos in CAL for d in (pos, tuple(-x for x in pos)))
    results = {}
    cases = (
        ("both_teacher_factors", target),
        ("teacher_mask_wrong_modulation", lambda _d, s: (Q(walsh_sign(3, s)), Q(0), Q(0), Q(0))),
        ("only_teacher_factor_0", lambda d, s: (*target(d, s)[:2], Q(0), Q(0))),
        ("orthogonal_crossed_mask", lambda _d, s: (Q(walsh_sign(5, s)), Q(0), Q(0), Q(0))),
    )
    for name, encode in cases:
        rows = panel(symmetric, encode)
        coefficients = {m: tuple(walsh(encode, d, m) for d in symmetric) for m in range(16)}
        assert sum((average(power(v) for v in c) for c in coefficients.values()), Q(0)) == average(
            power(z) for z, _ in rows)
        results[name] = {}
        for group, mask in enumerate((3, 12)):
            energies = average(power(v) for v in coefficients[mask])
            cov = tuple(tuple(population_cov(tuple(z[i] for z, _ in rows),
                                              tuple(t[j] for _, t in rows))
                              for j in range(2*group, 2*group+2)) for i in range(4))
            from_walsh = tuple(tuple(average(w[i] * d[j] for w, d in zip(coefficients[mask], symmetric,
                                                                           strict=True))
                                     for j in range(2*group, 2*group+2)) for i in range(4))
            assert cov == from_walsh
            results[name][str(mask)] = (str(energies), str(sum((power(v) for v in cov), Q(0))))
    assert results["both_teacher_factors"] == {"3": ("1/2", "1/8"), "12": ("1/2", "1/8")}
    assert results["teacher_mask_wrong_modulation"] == {"3": ("1", "0"), "12": ("0", "0")}
    assert results["only_teacher_factor_0"]["12"] == ("0", "0")
    assert results["orthogonal_crossed_mask"] == {"3": ("0", "0"), "12": ("0", "0")}
    return results


def check_radial_normalization():
    fit_raw = tuple((Q(x),) for x in (2, 3, 4))
    eval_raw = tuple((Q(x),) for x in (1, 5))

    def targets(rows):
        return tuple((x-3,) for x, in rows)

    def unit(rows):
        return tuple((x/abs(x),) for x, in rows)

    fit_targets, eval_targets = targets(fit_raw), targets(eval_raw)
    fit_unit, eval_unit = unit(fit_raw), unit(eval_raw)
    assert all(row == (1,) for row in eval_unit + fit_unit)
    fit_predictor = affine(tuple(zip(fit_raw, fit_targets, strict=True)))
    raw_r2 = score(tuple(zip(eval_raw, eval_targets, strict=True)), fit_predictor)
    mean_target = average(x for x, in fit_targets)
    unit_r2 = score(tuple(zip(eval_unit, eval_targets, strict=True)), lambda _row: (mean_target,))
    assert raw_r2 == 1 and unit_r2 == 0
    assert len(set(eval_unit)) == 1 and len(set(eval_targets)) == 2

    scaled_fit = tuple(tuple(x/7 for x in row) for row in fit_raw)
    scaled_eval = tuple(tuple(x/7 for x in row) for row in eval_raw)
    scaled_predictor = affine(tuple(zip(scaled_fit, fit_targets, strict=True)))
    scaled_r2 = score(tuple(zip(scaled_eval, eval_targets, strict=True)), scaled_predictor)
    assert scaled_r2 == raw_r2
    return {"raw_affine_r2": str(raw_r2), "global_rescale_affine_r2": str(scaled_r2),
            "unit_features_mean_r2": str(unit_r2), "unit_feature_collapse": True}

def check_e337_direction_capacity():
    groups = {}
    tuple_count = 0
    for row in product(range(-4, 5), repeat=4):
        divisor = gcd(*row)
        if not divisor:
            continue
        primitive = tuple(x//divisor for x in row)
        tag = "kam-e320-direction-v1/" + ",".join(map(str, primitive))
        bucket = int.from_bytes(sha256(tag.encode("ascii")).digest()[:8], "big") % 100
        if 60 <= bucket < 80:
            tuple_count += 1
            sign = next(x for x in primitive if x)
            canonical = primitive if sign > 0 else tuple(-x for x in primitive)
            groups.setdefault(canonical, set()).add(primitive)
    assert tuple_count == 1343
    assert len(groups) == 1071
    assert Counter(map(len, groups.values())) == {1: 955, 2: 116}
    assert len(groups) - 18 >= 96 + 192
    return {"groups": len(groups), "eligible_integer_tuples": tuple_count,
            "single_orientation_groups": 955, "both_orientation_groups": 116,
            "capacity_after_at_most_18_exclusions": len(groups) - 18}


if __name__ == "__main__":
    print(json.dumps({"study": "kam-e337-generated-only-estimand-fixture-v1",
                      "factor_cases_mask_energy_and_squared_target_covariance": check_factor_energy_vs_covariance(),
                      "coordinate_cases_raw_positive_signed_affine_r2": check_distinct_error_modes(),
                      "radial_normalization": check_radial_normalization(),
                      "direction_capacity": check_e337_direction_capacity(),
                      "checkpoints_native_data_or_held_locks_read": False},
                     sort_keys=True, indent=2))
