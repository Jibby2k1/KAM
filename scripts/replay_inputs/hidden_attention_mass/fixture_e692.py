"""Independent exact rational projection, finite edits, and comparator witnesses."""
from fractions import Fraction as F
import json
import random


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), F())


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def scale(a, x):
    return tuple(a * entry for entry in x)


def project(row, basis):
    # Orthogonal (not necessarily unit) supplied basis.
    result = tuple(F() for _ in row)
    for axis in basis:
        result = add(result, scale(dot(row, axis) / dot(axis, axis), axis))
    return result


def units(n):
    return tuple(tuple(F(i == j) for i in range(n)) for j in range(n))


def radius_sq(p, basis):
    check_rows = [(mass, project(e, basis))
                  for mass, e in zip(p, units(len(p)), strict=True)]
    active = [(mass * mass / dot(z, z), idx, z)
              for idx, (mass, z) in enumerate(check_rows) if any(z)]
    return min(active, default=None)


def verify_simplex(p, values, delta):
    p1 = add(p, delta)
    assert sum(p1) == 1 and min(p1) >= 0
    assert dot(values, p1) == dot(values, p)
    return p1


def three_key_witness():
    values = (-1, 0, 1)
    basis = ((1, -2, 1),)
    p = (F(1, 3),) * 3
    q, first_face, z_face = radius_sq(p, basis)
    assert (q, first_face) == (F(1, 6), 1)
    l = (0, 1, 0)
    z = project(l, basis)
    assert z == z_face and dot(z, z) == F(2, 3)
    assert q * dot(z, z) == F(1, 9)
    for numerator in range(-40, 41):
        target = F(numerator, 120)
        delta = scale(target / dot(z, z), z)
        verify_simplex(p, values, delta)
        assert dot(l, delta) == target and dot(delta, delta) <= q
    face = scale(-F(1, 3) / dot(z, z), z)
    outside = scale(F(101, 100), face)
    assert verify_simplex(p, values, face)[first_face] == 0
    assert dot(outside, outside) > q and add(p, outside)[first_face] < 0
    one_sided = scale(F(2, 3) / dot(z, z), z)
    assert verify_simplex(p, values, one_sided) == (0, 1, 0)
    assert dot(l, one_sided) == F(2, 3)
    assert not any(project(values, basis))
    assert radius_sq(p, ()) is None
    return {"inradius_squared": str(q), "mass_interval_at_inradius": ["-1/3", "1/3"],
            "valid_larger_one_sided_mass": "2/3", "constructive_interval_points": 81}


def matched_controls():
    p = (F(1, 4),) * 4
    v, h, n = (tuple(F(entry, 2) for entry in a)
               for a in ((1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1)))
    assert all(sum(a) == 0 and dot(a, a) == 1 for a in (v, h, n))
    assert dot(v, h) == dot(v, n) == dot(h, n) == 0
    values = scale(2, v)
    l = add(v, h)
    r = F(1, 4)
    hidden, sham, visible = (scale(r, a) for a in (h, n, v))
    assert all(dot(d, d) == r * r and min(add(p, d)) > 0 for d in (hidden, sham, visible))
    assert all(sum(d) == 0 for d in (hidden, sham, visible))
    assert dot(l, hidden) == dot(l, visible) == r and dot(l, sham) == 0
    assert dot(values, hidden) == dot(values, sham) == 0 and dot(values, visible) == 2 * r

    # Isotropic on the one-dimensional visible space. This point saturates the split bound.
    # The visible cap is binding: the unconstrained normalized coefficient is 2/sqrt(5).
    a, b, total_radius, eps, sigma = F(1), F(2), F(5, 16), F(1, 2), F(2)
    e, w = scale(F(3, 16), h), scale(F(1, 4), v)
    mixed = add(e, w)
    assert dot(mixed, mixed) == total_radius * total_radius and dot(e, w) == 0
    assert dot(values, mixed) == eps and dot(w, w) == (eps / sigma) ** 2
    assert b * b * total_radius * total_radius > (a * a + b * b) * dot(w, w)
    robust_l = add(scale(a, h), scale(b, v))
    assert dot(robust_l, mixed) == F(11, 16) and min(add(p, mixed)) > 0
    return {"matched_control_dose": "1/4", "matched_target_mass": "1/4",
            "visible_control_write": "1/2", "in_kernel_sham_mass_and_write": 0,
            "tolerated_support_at_binding_cap": "11/16"}


def long_key_witness():
    # The augmented columns for classes 0..128 are independent: class 0 has
    # value zero, each remaining class carries a distinct unit value. The other
    # 31 columns are repeats, so the entire kernel consists of within-class edits.
    classes = tuple(range(129)) + tuple(range(31))
    counts = tuple(classes.count(i) for i in range(129))
    assert counts == (2,) * 31 + (1,) * 98
    baseline = (F(1, 160),) * 160
    unit = units(len(classes))
    t = F(1, 640)
    hidden = scale(t, add(unit[0], scale(-1, unit[129])))
    sham = scale(t, add(unit[1], scale(-1, unit[130])))
    visible = scale(t, add(unit[0], scale(-1, unit[120])))
    metadata = {}
    for name, delta in (("hidden", hidden), ("sham", sham), ("visible", visible)):
        assert sum(delta) == 0 and min(add(baseline, delta)) > 0
        sums = tuple(sum(d for c, d in zip(classes, delta, strict=True) if c == i)
                     for i in range(129))
        check = F() if name == "sham" else t
        assert dot(delta, delta) == 2 * t * t and delta[0] == check
        assert (not any(sums[1:])) == (name != "visible")
        metadata[name] = {"mass": str(delta[0]), "write_norm_squared": str(dot(sums[1:], sums[1:]))}
    return {"visible_tokens": 160, "value_dim": 128, "nullity": 31,
            "dose_squared": str(2 * t * t), "controls": metadata}


def seeded_checks():
    rng = random.Random(692_021)
    n = 0
    for width in (4, 8, 12):
        for _ in range(128):
            p_raw = [rng.randrange(1, 41) for _ in range(width)]
            p = tuple(F(m, sum(p_raw)) for m in p_raw)
            # Disjoint two-token contrasts comprise a known Euclidean kernel.
            pair_values = [rng.randrange(-10, 11) for _ in range(width // 2)]
            values = tuple(v for v in pair_values for _ in range(2))
            basis = tuple(add(units(width)[i], scale(-1, units(width)[i + 1]))
                          for i in range(0, width, 2))
            r2, k, zk = radius_sq(p, basis)
            face = scale(-p[k] / dot(zk, zk), zk)
            assert dot(face, face) == r2 and verify_simplex(p, values, face)[k] == 0
            assert add(p, scale(F(1001, 1000), face))[k] < 0
            l = tuple(F(rng.randrange(-5, 6)) for _ in range(width))
            z = project(l, basis)
            if any(z):
                # Use an exact rational multiple. Its energy attains the Cauchy equality.
                edit = scale(min(p) / (2 * max(abs(a) for a in z)), z)
                verify_simplex(p, values, edit)
                assert dot(l, edit) ** 2 == dot(z, z) * dot(edit, edit)
            else:
                assert all(dot(l, a) == 0 for a in basis)
            n += 1
    return n


if __name__ == "__main__":
    print(json.dumps({"three_key": three_key_witness(), "controls": matched_controls(),
                      "long_head": long_key_witness(), "seeded_exact_rows": seeded_checks()}, sort_keys=True, separators=(",", ":")))
