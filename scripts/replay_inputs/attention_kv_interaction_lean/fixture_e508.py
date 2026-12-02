"""Check immediate attention interactions with exact rational vector arithmetic."""

from fractions import Fraction as F
import json
from random import Random


def read(prob, values):
    return tuple(sum(p * x for p, x in zip(prob, col, strict=True)) for col in zip(*values, strict=True))


def add(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def interaction(p, q, original, edited):
    return sub(sub(read(q, edited), read(q, original)), sub(read(p, edited), read(p, original)))


def main():
    rng = Random(508031)
    for _ in range(4096):
        n = rng.randrange(1, 8)
        counts = [[rng.randrange(1, 12) for _ in range(n)] for _ in range(2)]
        p, q = (tuple(F(x, sum(one)) for x in one) for one in counts)
        values = [(F(rng.randrange(-6, 7), 3), F(rng.randrange(-6, 7), 5)) for _ in range(n)]
        mask = [bool(rng.getrandbits(1)) for _ in range(n)]
        delta = [(F(rng.randrange(-5, 6), 7), F(rng.randrange(-5, 6), 2)) if bit else (F(0), F(0)) for bit in mask]
        changed = [add(a, d) for a, d in zip(values, delta, strict=True)]
        i = interaction(p, q, values, changed)
        local = read(sub(q, p), delta)
        assert i == local
        bound = sum(abs(a-b) for a, b, bit in zip(p, q, mask, strict=True) if bit)
        projection = lambda a: 2*a[0]-3*a[1]
        magnitude = max((abs(projection(a)) for a, bit in zip(delta, mask, strict=True) if bit), default=0)
        assert abs(projection(i)) <= bound*magnitude
        dose = (F(3, 2), F(-1, 4))
        constant = [add(a, dose) if bit else a for a, bit in zip(values, mask, strict=True)]
        mass = sum(b-a for a, b, bit in zip(p, q, mask, strict=True) if bit)
        assert interaction(p, q, values, constant) == tuple(mass*v for v in dose)
        assert interaction(p, q, values, [add(a, dose) for a in values]) == (0, 0)
    p, q = (F(1, 3), F(2, 3)), (F(2, 3), F(1, 3))
    assert interaction(p, q, [(0,), (0,)], [(3,), (0,)]) == (1,)
    assert interaction(p, q, [(0,), (0,)], [(0,), (3,)]) == (-1,)
    print(json.dumps({'generated_only': True, 'exact_vector_rosters': 4096,
                      'equal_dose_opposite_interactions': [1, -1], 'normalized_weight_vectors': True}, sort_keys=True))


if __name__ == '__main__':
    main()
