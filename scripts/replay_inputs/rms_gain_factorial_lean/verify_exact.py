"""Independently check the four-view gain decomposition with rational arithmetic."""
from fractions import Fraction
from itertools import product
import json

DIRECTIONS = (1, -1, -1, 1)
PROBES = ((1, 1, 1, 1), (-1, -1, 1, 1), (-1, 1, -1, 1))


def contrast(x):
    return Fraction(sum(v*s for v, s in zip(x, DIRECTIONS, strict=True)), 4)


def project(x):
    delta = contrast(x)
    return tuple(v - s*delta for v, s in zip(x, DIRECTIONS, strict=True))


def component_mul(a, b):
    return tuple(x*y for x, y in zip(a, b, strict=True))


def main():
    domain = (-2, -1, 0, 1, 2)
    gain_tuples = list(product(map(Fraction, ("1/5", "1/2", "1", "2")), repeat=4))
    for gain in gain_tuples:
        assert (all(contrast(component_mul(probe, gain)) == 0 for probe in PROBES)
                == (len(set(gain)) == 1))
    decomposition = 0
    for i, x in enumerate(product(domain, repeat=4)):
        for j in range(17):
            old = gain_tuples[(i*31 + j*17) % len(gain_tuples)]
            new = gain_tuples[(i*19 + j*23) % len(gain_tuples)]
            delta = contrast(x)
            frozen = contrast(component_mul(project(x), old))
            assert frozen == contrast(component_mul(x, old)) - sum(old)*delta/4
            shift = tuple(a-b for a, b in zip(new, old, strict=True))
            recomputed = contrast(component_mul(project(x), new))
            assert recomputed == frozen + contrast(component_mul(project(x), shift))
            assert contrast(project(component_mul(x, new))) == 0
            assert project(component_mul(x, (new[0],)*4)) == component_mul(project(x), (new[0],)*4)
            decomposition += 1
    x = (-1, 1, 1, 3)
    assert contrast(x) == 0 and contrast(tuple(Fraction(v, abs(v)) for v in x)) == Fraction(-1, 2)
    print(json.dumps({"gain_schedules": len(gain_tuples), "fixed_additive_probes": len(PROBES),
                      "signed_decompositions": decomposition, "scalar_rms_fixture": "0 to -1/2"},
                     sort_keys=True))


if __name__ == "__main__":
    main()
