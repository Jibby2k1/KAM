"""Exact, independent finite checks for the output-head centering identities."""

from fractions import Fraction as Q
from itertools import product
import json
from random import Random


def score(errors, predictions):
    assert len(errors) == len(predictions)
    return sum((e * h for e, h in zip(errors, predictions)), Q(0))


def raw_head(w, bias, features):
    return tuple(w * h + bias for h in features)


def centered_head(w, c, mean, features):
    return tuple(w * (h - mean) + c for h in features)


def equal_difference(first, second):
    return tuple(a - b for a, b in zip(first, second))


def check_case(errors, features, mean, shift, w, b, dw, db):
    native = score(errors, features)
    shared = score(errors, (mean,) * len(features))
    residual = score(errors, tuple(h - mean for h in features))
    assert native == shared + residual
    assert (native == residual) == (shared == 0)
    assert residual == score(errors, tuple(h + shift - (mean + shift) for h in features))

    # Same physical displacement in the old and new coordinates.
    c = b + w * mean
    c_step = c + db + dw * mean
    assert c - w * mean == b
    base = raw_head(w, b, features)
    before = centered_head(w, c, mean, features)
    after = centered_head(w + dw, c_step, mean, features)
    assert before == base
    assert after == raw_head(w + dw, b + db, features)
    direct_change = score(errors, equal_difference(after, before))
    assert direct_change == native * dw + sum(errors) * db
    assert direct_change == residual * dw + sum(errors) * (db + dw * mean)

    # Reconstruct each slope from two actual discrete moves of equal size.
    c0 = w * mean
    before = centered_head(w, c0, mean, features)
    midpoint = centered_head(w + dw, c0, mean, features)
    end = centered_head(w + dw, (w + dw) * mean, mean, features)
    assert before == raw_head(w, 0, features)
    assert end == raw_head(w + dw, 0, features)
    assert equal_difference(end, midpoint) == ((dw * mean,) * len(features))
    if dw:
        assert score(errors, equal_difference(midpoint, before)) / dw == residual
        assert score(errors, equal_difference(end, before)) / dw == native


def main():
    tested = 0
    contact = (Q(0), Q(2))
    mean = sum(contact) / len(contact)
    aligned_errors = (Q(0), Q(1))
    cancelling_errors = (Q(1), Q(0))
    observed = []
    for errors in (aligned_errors, cancelling_errors):
        native = score(errors, contact)
        # Compute the centered component by direct contraction on the contrast.
        centered_only = score(errors, (-Q(1), Q(1)))
        common = mean * sum(errors)
        observed.append([native, common, centered_only])
    assert observed == [[2, 1, 1], [0, 1, -1]]

    choices = (Q(-1), Q(0), Q(1))
    for n in range(4):
        for features in product(choices, repeat=n):
            for errors in product(choices, repeat=n):
                sample_mean = sum(features) / n if n else Q(0)
                for center in (sample_mean, Q(7, 5)):
                    check_case(errors, features, center, Q(-3, 2), Q(2, 3), Q(-3, 4), Q(-5, 7), Q(4, 9))
                    tested += 1
    exhaustive = tested

    rng = Random(398233)

    def scalar():
        return Q(rng.randrange(-15, 16), rng.randrange(1, 11))

    for _ in range(512):
        n = rng.randrange(1, 13)
        h = tuple(scalar() for _ in range(n))
        e = tuple(scalar() for _ in range(n))
        for center in (sum(h) / n, scalar()):
            check_case(e, h, center, scalar(), scalar(), scalar(), scalar(), scalar())
            tested += 1
    print(json.dumps({
        "exact_rational_generated_only": True,
        "finite_panels_checked": tested,
        "enumerated_small_panels": exhaustive,
        "seeded_rational_panels": tested - exhaustive,
        "empirical_mean_witnesses_raw_common_centered": [[int(v) for v in row] for row in observed],
        "checks_include_matched_initial_point_and_bias_free_update": True,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
