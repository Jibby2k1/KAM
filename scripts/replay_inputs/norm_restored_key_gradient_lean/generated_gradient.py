"""Check the proved derivative numerically for generated coordinatewise SiLU."""

from math import exp, hypot, isclose
import json


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def silu(x):
    return x / (1 + exp(-x))


def silu_derivative(x):
    p = 1 / (1 + exp(-x))
    return p + x * p * (1 - p)


def restore(x):
    y = [silu(v) for v in x]
    ratio = hypot(*x) / hypot(*y)
    return [ratio * v for v in y]


def derivative(x, h):
    y = [silu(v) for v in x]
    gy = [silu_derivative(a) * b for a, b in zip(x, h, strict=True)]
    a, b = hypot(*x), hypot(*y)
    u = [z / b for z in y]
    radial = dot(x, h) / a
    crossing = dot(u, gy)
    tangent = [z - crossing * w for z, w in zip(gy, u, strict=True)]
    dx = [radial * w + (a / b) * v for w, v in zip(u, tangent, strict=True)]
    assert isclose(dot(u, dx), radial, rel_tol=1e-11, abs_tol=1e-11)
    assert isclose(dot(dx, dx), radial**2 + (a/b)**2*dot(tangent, tangent), rel_tol=1e-11)
    return dx


def main():
    assert __debug__
    checks = 0
    for i in range(1, 21):
        x = [i/7, (-1)**i * (i+1)/9, -i/6, .1]
        for h in ([1., -2., .5, .25], [0., .125, -1., -1.], x):
            d = derivative(x, h)
            step = 2**-17
            lhs, rhs = [restore([a + sign*step*b for a, b in zip(x, h, strict=True)]) for sign in (-1, 1)]
            numeric = [(v-u)/(2*step) for u, v in zip(lhs, rhs, strict=True)]
            assert all(isclose(q, t, rel_tol=1e-7, abs_tol=1e-8) for q, t in zip(numeric, d, strict=True))
            assert isclose(hypot(*restore(x)), hypot(*x), rel_tol=1e-12)
            checks += 1
    print(json.dumps({"generated_directional_checks": checks, "all_norm_radial_and_energy_checks": True}, sort_keys=True))


if __name__ == "__main__":
    main()
