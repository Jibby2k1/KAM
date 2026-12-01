"""Check the equal-length guard on exact rational plane directions."""
from fractions import Fraction as F
from itertools import product


def dot(a, b):
    assert len(a) == len(b)
    return sum(x*y for x, y in zip(a, b))


def minus(a, b):
    assert len(a) == len(b)
    return tuple(x-y for x, y in zip(a, b))


def scaled(a, scale):
    return tuple(scale*x for x in a)


def distance_squared(a, b):
    difference = minus(a,b)
    return dot(difference,difference)


def run():
    directions = {(F(-1), F(0)), (F(1), F(0))}
    for p in range(-16, 17):
        for q in range(1, 9):
            t = F(p, q)
            directions.add(((1 - t*t)/(1+t*t), 2*t/(1+t*t)))
    checked = 0
    for guard, a, b, norm_update in product(
        ((F(1), F(0)), (F(0), F(1)), (F(3, 5), F(4, 5)), (F(-3, 5), F(4, 5))),
        (F(3), F(4)), (1, -1), (5, 10),
    ):
        tangent_axis = (-guard[1], guard[0])
        advance = norm_update * a/5
        tangent_norm = norm_update * F(4 if a == 3 else 3, 5)
        step = tuple(h * advance + k * b * tangent_norm for h, k in zip(guard, tangent_axis))
        tangent = minus(step, scaled(guard, dot(guard, step)))
        assert dot(step,step) == norm_update**2 and dot(guard,tangent) == 0 and dot(step,tangent) == tangent_norm**2
        nearest = scaled(tangent, norm_update/tangent_norm)
        assert dot(nearest,nearest) == norm_update**2 and dot(guard,nearest) == 0
        assert dot(nearest,step)/norm_update**2 == tangent_norm/norm_update
        attained = distance_squared(nearest, step)
        rotated = {tuple(norm_update*(x*h + y*k) for h, k in zip(guard, tangent_axis))
                   for x, y in directions}
        for option in rotated:
            assert dot(option,option) == norm_update**2
            if dot(guard, option) <= 0:
                current = distance_squared(option, step)
                assert attained <= current and (attained == current) == (option == nearest)
                checked += 1
    print(f"Verified {checked} feasible equal-length exact rational comparisons.")


if __name__ == "__main__":
    run()
