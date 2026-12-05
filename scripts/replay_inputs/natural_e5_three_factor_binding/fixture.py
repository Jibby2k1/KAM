"""Check source parity, functional score parity, and embedding geometry."""

from itertools import product

import numpy as np
import torch

from prepare import surface
from run import ARMS, Head, PARITY, WALSH, WIDTH, HIDDEN, panel, projection, geometry, evaluate


def main():
    torch.set_num_threads(1)
    example = {"views": [{"role": a, "assignment": b, "query": f"Request {a} and record mapping {b}.",
                          "gold": 1^a^b} for a,b in product((0,1),repeat=2)]}
    prompts, answers = surface(example)
    assert len(set(prompts)) == 8
    assert np.array_equal(1-2*np.asarray(answers), -PARITY)
    assert np.array_equal(WALSH.T @ WALSH, 8*np.eye(8))

    generator = np.random.default_rng(17)
    n = 80
    q = generator.normal(size=(n,8,384))*.1
    keys = generator.normal(size=(n,2,384))*.1
    label = np.tile(np.asarray(answers),(n,1))
    chart = projection((q,keys,label))
    assert np.allclose(chart[1].T@chart[1], np.eye(WIDTH))
    altered = panel((q,keys,label),chart,"separate_effects")
    assert torch.allclose(altered[0], -altered[0].flip(1))
    init = torch.Generator().manual_seed(20)
    model = Head(torch.randn(HIDDEN,WIDTH,dtype=torch.float64,generator=init))
    base = model(*altered[:2],"affine")
    for arm in ARMS:
        assert torch.equal(base,model(*altered[:2],arm))
    with torch.no_grad():
        model.outward.copy_(torch.randn(HIDDEN,WIDTH,dtype=torch.float64,generator=init)*.1)
    for arm in ARMS:
        answers = evaluate(model,altered,arm,"separate_effects")
        if arm in ("affine","silu"):
            assert answers["strict"] == 0.
        else:
            assert answers["remove"]["strict"] == 0.
    view = geometry((q,keys,label))
    assert np.array(view["group_centered_centroids_2d"]).shape == (8,2)
    assert np.isclose(sum(view["nonconstant_energy_fractions"]),1.)
    print("Natural-text factorial fixture passed")


if __name__ == "__main__":
    main()
