"""Independent checks for reflection, the explicit witness, and the shared fit graph."""

from itertools import product

import torch

from run import ARMS, DERIVATIVE, Head, WIDTH, HIDDEN, assess, basis, panel, role_audit


def main():
    torch.set_num_threads(1)
    audit = role_audit()
    assert set(audit) == {"fit", "development", "held"}
    assert all(len(role) == 72 for role in audit.values())
    data = panel(432109, basis(432109), 2, "colocated", stress=True)
    model = Head(torch.randn(HIDDEN, WIDTH, dtype=torch.float64))
    for arm in ARMS:
        scores = model(*data[:2], arm)
        assert bool((scores == 0).all())
    with torch.no_grad():
        model.outward.copy_(torch.arange(HIDDEN, dtype=torch.float64)/HIDDEN)
    for arm in ARMS:
        stats = assess(model, data, arm, "colocated")
        assert stats["remove_odd_addition_strict"] == 0
    for lane in ("colocated", "split"):
        query, key, label = panel(431209, basis(431209), 0, lane)
        assert torch.equal(key, -key.flip(1)) if lane == "split" else torch.equal(key, key.flip(1))
        assert torch.equal(label, -label.flip(1))
    model = Head(torch.eye(WIDTH, dtype=torch.float64))
    x = torch.tensor([.05, .5, 2.0], dtype=torch.float64)[:, None]*torch.ones(1, WIDTH, dtype=torch.float64)
    terms, negative = model.terms(x), model.terms(-x)
    assert torch.equal(terms[..., 1], negative[..., 1])
    assert torch.allclose(terms[..., 2:], -negative[..., 2:], atol=1e-14, rtol=0)
    origin = torch.zeros(WIDTH, dtype=torch.float64, requires_grad=True)
    derivative, = torch.autograd.grad(model.terms(origin)[0, 2], origin)
    assert abs(float(derivative[0])) < 1e-14 and DERIVATIVE > 0
    for r, s, t in product((-2., .5), repeat=3):
        numerator = (r+s+t)**3 - (r+s-t)**3 - (r-s+t)**3 + (r-s-t)**3
        assert numerator/24 == r*s*t
    print("Generated reflection, matching and cubic-product fixtures passed")


if __name__ == "__main__":
    main()
