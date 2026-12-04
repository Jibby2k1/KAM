"""Generated checks for the exact fork, projections and paired sufficient counts."""

from copy import deepcopy
from itertools import product

import numpy as np
import torch

import factor_fork as fork
import grade_fork as grade


def fail(function, expect):
    try:
        function()
    except ValueError as error:
        assert expect in str(error), error
    else:
        raise AssertionError("a generated incompatibility passed")


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.left = torch.nn.Parameter(torch.tensor([[1., 0.], [-2., 3.]]))
        self.right = torch.nn.Parameter(torch.tensor([[3., 4.], [1., -1.]]))
        self.out = torch.nn.Parameter(torch.tensor([.1, -.05]))

    def cost(self):
        return (self.left.T @ (self.out[:, None] * self.right)).square().mean()


def step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    model.cost().backward()
    optimizer.step()


def projection_case():
    anchor = torch.tensor([[1., 0.], [0., -2.]])
    candidate = torch.tensor([[0., -3.], [4., 0.]])
    expected = {
        "full": candidate, "hold_both": anchor,
        "norm_only": torch.tensor([[3., 0.], [0., -4.]]),
        "direction_only": torch.tensor([[0., -1.], [2., 0.]]),
    }
    for arm, answer in expected.items():
        issued, radial, angular = fork.projection(candidate, anchor, arm)
        assert torch.equal(issued, answer)
        assert radial == angular == 0.
    fail(lambda: fork.projection(torch.zeros_like(candidate), anchor, "direction_only"), "zero or nonfinite")
    fail(lambda: fork.projection(candidate, anchor.T, "full"), "unexpected factor projection geometry")


def native_fork_case():
    root = Toy()
    optimizer = fork.optimizer_for(root, .045, .001)
    for _ in range(4):
        step(root, optimizer)
    twins = {arm: fork.deep_fork(root, optimizer, Toy, .045, .001) for arm in fork.ARMS}
    fork.require_disjoint([(root, optimizer), *twins.values()])
    fail(lambda: fork.require_disjoint([(root, optimizer)] * 2), "share mutable storage")
    before = deepcopy(root.state_dict())
    old_moments = deepcopy(optimizer.state_dict())
    fork.optimizer_named(root, optimizer, 4)
    for model, opt in twins.values():
        step(model, opt)
        fork.optimizer_named(model, opt, 5)
    complete = [(model.state_dict(), opt.state_dict()) for model, opt in twins.values()]
    assert all(fork.tree_equal(bundle, complete[0]) for bundle in complete)
    anchor = {name: tensor.detach().clone() for name, tensor in root.named_parameters() if name in fork.FACTORS}
    for arm, (model, opt) in twins.items():
        readout = model.out.detach().clone()
        moments = deepcopy(opt.state_dict())
        stats = fork.new_metrics()
        fork.apply_projection(model, anchor, anchor, arm, .045, .001, stats)
        assert fork.tree_equal(model.out.detach(), readout)
        assert fork.tree_equal(opt.state_dict(), moments)
        if arm == "hold_both":
            for name in fork.FACTORS:
                assert fork.tree_equal(getattr(model, name).detach(), anchor[name])
        assert all(stats[label] <= fork.PRECISION_TOL for label in ("max_relative_radius_error",
                                                                    "max_unit_direction_error"))
    first_model, first_opt = twins["full"]
    first_opt.state[first_model.left]["exp_avg"].zero_()
    assert fork.tree_equal(root.state_dict(), before) and fork.tree_equal(optimizer.state_dict(), old_moments)
    fail(lambda: fork.optimizer_named(first_model, first_opt, 6), "clock changed")


def bootstrap_case():
    same_group = np.array(list(product(grade.COUNTS, range(3), range(2))))
    lengths, gaps, pair = same_group.T
    fixed = np.array([[False, False, True, True], [False, False, True, False]])
    fitted = [fixed[pair], np.roll(fixed, shift=1, axis=0)[pair]]
    rng = np.random.Generator(np.random.PCG64(fork.DRAW_SEED))
    by_seed, mean, radius = grade.paired_bootstrap(fitted, [(lengths, gaps)] * 2, 400, rng)
    np.testing.assert_array_equal(by_seed, [[.75, 1.], [.75, 1.]])
    np.testing.assert_array_equal(mean, [.75, 1.])
    assert 0. < radius < .25
    completely_fixed = [np.repeat(fixed[[0]], len(pair), axis=0)]
    _, effect, no_noise = grade.paired_bootstrap(completely_fixed, [(lengths, gaps)], 100, rng)
    assert no_noise == 0.
    np.testing.assert_array_equal(effect, [1., 1.])


if __name__ == "__main__":
    torch.set_num_threads(1)
    projection_case()
    native_fork_case()
    bootstrap_case()
    print("PASS all four projections, zero/layout rejection, exact fork clocks and model/moment storage isolation, and paired outcome-count bootstrap")
