"""Independent exact rational fixtures for linear pullback and angular separation."""

from fractions import Fraction as Q
from itertools import combinations, product
import json


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def scale(a, x):
    return tuple(a * t for t in x)


def square(x):
    return dot(x, x)


def apply(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def norm_cos_squared(x, y):
    return dot(x, y)**2 / (square(x) * square(y))


def unit(t):
    return (1 - t*t)/(1 + t*t), 2*t/(1 + t*t)


def check_uniform(matrix, endpoint_pairs):
    (a, b), (c, d) = matrix
    s, t, e = a*a+c*c, b*b+d*d, a*b+c*d
    determinant = s*t-e*e
    if not determinant:
        return 0
    lower_square = Q(determinant, s+t)
    # Independent PSD certification of J^T J minus the proposed squared lower bound.
    assert s-lower_square >= 0 and t-lower_square >= 0
    assert (s-lower_square)*(t-lower_square) >= e*e
    for u, v in endpoint_pairs:
        r = abs(dot(u, v))
        x, y = apply(matrix, u), apply(matrix, v)
        n1, n2 = square(x), square(y)
        upper_square = max(n1, n2)
        uniform = (lower_square / upper_square) * (1 - r)
        observed = lower_square * (1 - r) / 2 * (1/n1 + 1/n2)
        assert 0 < uniform <= observed <= 1
        actual_squared = norm_cos_squared(x, y)
        assert 0 <= actual_squared <= (1-observed)**2 <= (1-uniform)**2 < 1
    return len(endpoint_pairs)


def main():
    poles = tuple(map(unit, map(Q, ("-2", "-1", "-1/2", "-1/5", "0", "1/5", "1/2", "1", "2"))))
    assert len(set(poles)) == len(poles) and all(square(x) == 1 for x in poles)
    pairs = [(u, v) for u, v in combinations(poles, 2) if abs(dot(u, v)) < 1]
    tested = 0
    for a, b, c, d in product(range(-2, 3), repeat=4):
        tested += check_uniform(((a,b),(c,d)), pairs)

    orthogonal = ((Q(1),Q(0)),(Q(0),Q(1)))
    witness = []
    for signed in (-1, 1):
        for exponent in (0, 1, 2, 3, 4, 8, 16):
            shear = Q(0) if exponent == 0 else Q(1, 2**exponent)
            matrix = ((Q(1), Q(signed)), (Q(0), shear))
            x, y = (apply(matrix, z) for z in orthogonal)
            actual_squared = norm_cos_squared(x, y)
            assert dot(*orthogonal) == 0 and (dot(x,y) > 0) == (signed > 0)
            assert actual_squared == 1/(1 + shear*shear)
            if shear:
                assert actual_squared < 1
                assert actual_squared >= (1-shear*shear/2)**2
            else:
                relation = add(orthogonal[0], scale(-signed, orthogonal[1]))
                assert square(relation) == 2 and apply(matrix, relation) == (0,0)
                assert actual_squared == 1
            witness.append({"strict_span_injective": bool(shear), "image_cosine_sign": signed,
                            "image_cosine_square": str(actual_squared), "shear_scale": str(shear)})

    # Endpoint norm and pair lower bound are equal for an isometry, giving
    # equality in both versions of the certificate for all fixed raw pairs.
    identity = ((Q(1),Q(0)),(Q(0),Q(1)))
    for u,v in pairs:
        r = abs(dot(u,v))
        assert (1 - (1-r))**2 == norm_cos_squared(apply(identity,u),apply(identity,v))

    result = {
        "exact_generated_rational_only": True,
        "invertible_matrix_pair_certificates": tested,
        "exact_isometry_equalities": len(pairs),
        "shear_and_rank_one_signed_witnesses": witness,
        "raw_unit_directions": len(poles),
        "square_comparison_uses_nonnegative_cosine_envelopes": True,
    }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
