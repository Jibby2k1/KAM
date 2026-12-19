"""Recompute the worked example using only the Python standard library."""
from fractions import Fraction as F
from math import exp, isclose, log


def example():
    base = [F(24, 100), F(5, 100), F(1, 100), F(70, 100)]
    vote = [F(1, 3)] * 3 + [F(0)]
    alpha = F(15, 100)
    mass = sum(base[:3])
    new_mass = (1 - alpha) * mass + alpha
    b = 3 * log(1 + alpha / ((1 - alpha) * mass))
    raw = [float(p) * exp(b * v) for p, v in zip(base, vote)]
    boosted = [p * new_mass / mass for p in base[:3]] + [(1 - alpha) * base[-1]]
    mixed = [(1 - alpha) * p + alpha * v for p, v in zip(base, vote)]
    assert sum(base) == sum(vote) == sum(boosted) == sum(mixed) == 1
    assert sum(boosted[:3]) == sum(mixed[:3]) == new_mass
    print(f"b = {b:.9f}, support = {float(new_mass):.4f}")
    print("token  base    boost   mix     responsibility  extra log gain")
    for name, p, u, m, r in zip("ABCD", base, boosted, mixed, raw):
        assert isclose(r / sum(raw), u, rel_tol=1e-14)
        R = (1 - alpha) * p / m
        extra = log(m / u)
        print(f"{name:5s} {float(p):.4f}  {float(u):.4f}  {float(m):.4f}  "
              f"{float(R):.6f}        {extra:+.6f}")
        assert isclose(log(m / p), log(u / p) + extra, abs_tol=1e-14)


if __name__ == "__main__":
    example()
