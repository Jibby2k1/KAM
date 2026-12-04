"""Verify tangent algebra and controls on generated numbers only."""

import torch

from checkpoint_tangent import matcher, operator_parts, summarize, teacher_geometry, total_operator

DT = torch.float64


def exact_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)


def main():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(44061)
    l = torch.randn((5, 4), dtype=DT, generator=rng)
    r = torch.randn((5, 4), dtype=DT, generator=rng)
    w = torch.randn(5, dtype=DT, generator=rng)
    a = torch.randn(4, dtype=DT, generator=rng)
    b = torch.randn(4, dtype=DT, generator=rng)
    geometry = teacher_geometry(a, b)
    t, projs = geometry
    exact_close(sum(projs.values()), torch.eye(16, dtype=DT))
    for name, projector in projs.items():
        exact_close(projector @ projector, projector)
        for other, complement in projs.items():
            if other != name:
                exact_close(projector @ complement, torch.zeros_like(projector))

    parts = operator_parts(l, r, w, fit_factors=True)
    blocks = torch.autograd.functional.jacobian(lambda li, ri, wi: matcher(li, ri, wi).flatten(), (l, r, w))
    for key, jacobian in zip(("left_factor", "right_factor", "readout"), blocks, strict=True):
        flat = jacobian.reshape((16, -1))
        exact_close(parts[key], flat @ flat.T)
    operator = total_operator(parts)
    jacobian = torch.cat([jac.reshape(16, -1) for jac in blocks], dim=-1)
    exact_close(operator, jacobian @ jacobian.T)

    frozen = operator_parts(l, r, w, fit_factors=False)
    initial = operator_parts(l, r, torch.zeros_like(w), fit_factors=True)
    assert torch.equal(total_operator(initial), frozen["readout"])
    assert summarize(initial["left_factor"], geometry)["enrichment"] is None
    direct = summarize(torch.eye(16, dtype=DT), geometry)
    assert abs(direct["enrichment"] - 1.) < 1e-14
    assert abs(direct["effective_rank"] - 16.) < 1e-13
    assert direct["positive_numerical_rank"] == 16
    expected = dict(zip(projs, [1/16, 3/16, 3/16, 9/16], strict=True))
    for key, value in expected.items():
        assert abs(direct["projected_trace_fractions"][key] - value) < 1e-13

    l_rot, _ = torch.linalg.qr(torch.randn((4, 4), dtype=DT, generator=rng))
    r_rot, _ = torch.linalg.qr(torch.randn((4, 4), dtype=DT, generator=rng))
    joint = torch.kron(l_rot.contiguous(), r_rot.contiguous())
    rotated = total_operator(operator_parts(l @ l_rot.T, r @ r_rot.T, w, fit_factors=True))
    exact_close(rotated, joint @ operator @ joint.T)
    rotated_geometry = teacher_geometry(l_rot @ a, r_rot @ b)
    exact_close(rotated_geometry[0], joint @ t)
    original = summarize(operator, geometry)
    reduced = summarize(rotated, rotated_geometry)
    for key in ("trace", "teacher_response", "enrichment", "effective_rank", "teacher_leakage_fraction"):
        assert abs(original[key] - reduced[key]) < 1e-13

    scaled = operator_parts(2. * l, .5 * r, w, fit_factors=True)
    assert torch.equal(matcher(2. * l, .5 * r, w), matcher(l, r, w))
    assert torch.equal(scaled["readout"], parts["readout"])
    assert torch.equal(scaled["left_factor"], .25 * parts["left_factor"])
    assert torch.equal(scaled["right_factor"], 4. * parts["right_factor"])
    assert not torch.equal(total_operator(scaled), operator)
    try:
        invalid = operator.clone()
        invalid[0, 1] += .01
        summarize(invalid, geometry)
    except ValueError as exc:
        assert "asymmetric" in str(exc)
    else:
        raise AssertionError("an asymmetric tangent was accepted")
    print("PASS analytic vs autodiff, exact zero-readout/frozen identity, direct identity, orthogonal bases, and reciprocal factor gauge")


if __name__ == "__main__":
    main()
