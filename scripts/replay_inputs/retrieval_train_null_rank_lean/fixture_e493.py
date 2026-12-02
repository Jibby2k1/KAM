"""Exact matrix and directional checks for fixed-width train-null edits."""

from fractions import Fraction as F
import json
from random import Random


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def matrix(u, v):
    return [tuple(dot(col, key_col) for key_col in zip(*v, strict=True)) for col in zip(*u, strict=True)]


def score(w, q, k):
    return dot(q, [dot(row, k) for row in w])


def direction(w, a, b, x, y):
    return (score(w, a, x)-score(w, a, y))-(score(w, b, x)-score(w, b, y))


def rank(a):
    active = list(map(list, a))
    occupied = 0
    for col in range(len(active[0])):
        pivot = next((p for p in range(occupied, len(active)) if active[p][col]), None)
        if pivot is None:
            continue
        active[pivot], active[occupied] = active[occupied], active[pivot]
        lead = active[occupied]
        for row in active[occupied+1:]:
            alpha = row[col] / lead[col]
            row[:] = [x-alpha*y for x, y in zip(row, lead, strict=True)]
        occupied += 1
    return occupied


def main():
    rng = Random(493031)
    checked = changed_raw_training = 0
    for _ in range(1024):
        def vector(size):
            return [F(rng.randrange(-12, 13), 2 ** rng.randrange(4)) for _ in range(size)]

        r, n, m = rng.randrange(1, 4), 4, 5
        u, v, p = [vector(n) for _ in range(r)], [vector(m) for _ in range(r)], vector(n)
        index = rng.randrange(r)
        q1, q2 = vector(n), vector(n)
        x, y = vector(m), vector(m)
        if not any(p):
            continue
        coordinate = next(i for i, value in enumerate(p) if value)
        q2[coordinate] += (dot(p, q1)-dot(p, q2))/p[coordinate]
        w = matrix(u, v)
        factor_projection = dot(v[index], x)-dot(v[index], y)
        held_a = vector(n)
        held_b = vector(n)
        coeff = (dot(p, held_a)-dot(p, held_b))*factor_projection
        if not coeff:
            continue
        baseline = direction(w, held_a, held_b, x, y)
        for target in (F(-3, 2), F(0), F(7, 4)):
            t = (target-baseline)/coeff
            replacement = [row[:] for row in u]
            replacement[index] = [a+t*b for a, b in zip(u[index], p, strict=True)]
            edited = matrix(replacement, v)
            assert rank(w) <= r and rank(edited) <= r
            assert direction(w, q1, q2, x, y) == direction(edited, q1, q2, x, y)
            assert direction(edited, held_a, held_b, x, y) == target
            zero_query = q1[:]
            zero_query[coordinate] -= dot(p, zero_query)/p[coordinate]
            assert score(w, zero_query, x) == score(edited, zero_query, x)
            assert score(edited, q1, x)-score(w, q1, x) == t*dot(p, q1)*dot(v[index], x)
            changed_raw_training += int(score(edited, q1, x) != score(w, q1, x))
            checked += 1
    assert changed_raw_training and changed_raw_training < checked
    print(json.dumps({'generated_only': True, 'exact_rank_direction_controls': checked,
                      'paired_direction_fixed_with_raw_training_change': changed_raw_training,
                      'target_values_per_configuration': 3}, sort_keys=True))


if __name__ == '__main__':
    main()
