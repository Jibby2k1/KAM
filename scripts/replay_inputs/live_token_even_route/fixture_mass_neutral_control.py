"""Exercise the mass-neutral geometry independently on generated displacements."""

import numpy as np

from mass_neutral_control import mass_neutral_control


def check(result, q, values, gold, target):
    assert result.status == "qualified_float64", result
    weights = result.probabilities
    assert (weights > 0).all()
    np.testing.assert_allclose([weights.sum(), weights[gold].sum()], [q.sum(), q[gold].sum()], atol=1e-15)
    write = (weights - q) @ values
    np.testing.assert_allclose(result.write_delta, write, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(write), np.linalg.norm(target), atol=1e-14)
    assert abs(np.dot(write, target)) <= 1e-14


def main():
    q = np.repeat(0.25, 4)
    gold = np.array([True, True, False, False])
    values = np.array([[1, 1, 0], [1, -1, 0], [0, 0, 1], [0, 0, -1]])
    target = np.array([0.2, 0, 0])
    result = mass_neutral_control(q, gold, values, target)
    check(result, q, values, gold, target)
    assert result.ray_ceiling == 0.5
    assert mass_neutral_control(q, gold, values, [0.5, 0, 0]).status == "outside_selected_ray"
    assert mass_neutral_control(q, gold, values[:, :2], target[:2]).status == "degenerate_write_plane"
    assert mass_neutral_control(q, gold, values, [0, 0, 0]).status == "zero_target"
    assert mass_neutral_control(q, np.ones(4, dtype=bool), values, target).status == "pure_support"

    rng = np.random.Generator(np.random.PCG64(69335))
    for n in (1, 2, 3):
        for _ in range(64):
            values = rng.normal(size=(4, 9))
            q = rng.uniform(0.1, 0.4, size=4)
            q /= q.sum()
            gold = rng.permutation(4) < n
            target = 0.005 * rng.normal(size=9)
            result = mass_neutral_control(q, gold, values, target)
            check(result, q, values, gold, target)
    print("Generated masses, orthogonal write dose, exact ray stop and rank fallback passed.")


if __name__ == "__main__":
    main()
