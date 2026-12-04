"""Invented-row fixtures for the streamed basis construction."""

from hashlib import sha256
import json

import torch

from basis_construction import (
    BASIS_WIDTH_COUNTS, VIEWS, BasisAccumulator, BasisFamily, ConstructionStop, feature_derangement,
)


def roster():
    return tuple(BasisFamily(sha256(f"invented-family-{i}".encode()).hexdigest(), i % 2)
                 for i in range(sum(BASIS_WIDTH_COUNTS)))


def setup(*, gap=1e-6, rank_floor=1e-6, chunk=3, role="basis", register=None):
    parent = torch.eye(9, dtype=torch.float64)[:, :2].clone()
    parent[:, 0] *= -3
    return parent, BasisAccumulator(
        parent, roster() if register is None else register, role=role, shuffle_seed=271033, stratum_width=8,
        min_relative_singular=rank_floor, min_relative_eigengap=gap, chunk_rows=chunk,
    )


def fails(call, error, pattern=None):
    try:
        call()
    except error as raised:
        assert pattern is None or pattern in str(raised), str(raised)
        return raised
    raise AssertionError(f"expected {error.__name__}")


def near(a, b, atol=2e-13):
    torch.testing.assert_close(a, b, atol=atol, rtol=atol)


def random_prompts():
    random = torch.Generator().manual_seed(1832901)
    for index, family in enumerate(roster()):
        for view in VIEWS:
            raw = [0, 2, 4, 7, 12, 16, 22, 24, 31, 32]
            positions = torch.tensor(raw[:8 + index % 3])
            features = torch.randn(len(positions), 2, generator=random).bfloat16()
            covectors = torch.randn(len(positions), 9, generator=random).bfloat16()
            yield family.id, view, positions, features, covectors


def permutation_fixture(case_id, view, positions):
    kwargs = {"case_id": case_id, "view": view, "seed": 271033, "width": 8}
    permutation, singleton, strata = feature_derangement(positions, **kwargs)
    repeat, _, _ = feature_derangement(positions.clone(), **kwargs)
    torch.testing.assert_close(permutation, repeat, atol=0, rtol=0)
    assert sorted(permutation.tolist()) == list(range(len(positions)))
    bins = positions // kwargs["width"]
    torch.testing.assert_close(bins, bins[permutation], atol=0, rtol=0)
    assert strata == len(set(bins.tolist()))
    assert singleton == tuple(i for i in range(len(positions)) if int((bins == bins[i]).sum()) == 1)
    assert singleton == tuple(i for i, k in enumerate(permutation.tolist()) if i == k)
    return permutation, singleton


def replay_and_autograd():
    parent, state = setup()
    parent_parameter = parent.clone().requires_grad_(True)
    objective = parent_parameter.new_zeros(())
    explicit_c = parent.new_zeros((9, 9))
    explicit_shuffled = parent.new_zeros((9, 2))
    explicit_singleton = parent.new_zeros((9, 2))
    energy_g = energy_t = singleton_g = singleton_t = 0.
    shuffle_rows = singleton_count = 0

    for case_id, view, positions, features, covectors in random_prompts():
        permutation, singleton = permutation_fixture(case_id, view, positions)
        t, g = features.double(), covectors.double()
        # Each synthetic per-view linear loss has the supplied bare rowwise
        # derivative, just as a per-target-averaged native loss supplies g.
        weight = 0.5 / 8 * 0.5
        objective = objective + weight * ((t @ parent_parameter.T) * g).sum()
        for i, (read, gradient) in enumerate(zip(t, g)):
            explicit_c += weight * torch.outer(gradient, gradient)
            explicit_shuffled += weight * torch.outer(gradient, t[permutation[i]])
            energy_t += weight * float(read.square().sum())
            energy_g += weight * float(gradient.square().sum())
            if i in singleton:
                explicit_singleton += weight * torch.outer(gradient, read)
                singleton_t += weight * float(read.square().sum())
                singleton_g += weight * float(gradient.square().sum())
        shuffled_t = t.index_select(0, permutation)
        # All per-prompt weights are constant, including support at zero-gradient
        # rows. Derangement then preserves both feature marginal moments.
        near(shuffled_t.sum(0), t.sum(0), atol=0.)
        near(shuffled_t.T @ shuffled_t, t.T @ t, atol=0.)
        singleton_count += len(singleton)
        shuffle_rows += len(t) - len(singleton)
        state.add_prompt(case_id, view, positions, features, covectors)

    true_gradient = torch.autograd.grad(objective, parent_parameter)[0]
    moments = state.read_moments()
    near(moments.paired, true_gradient)
    near(moments.marginal, explicit_c)
    near(moments.shuffled, explicit_shuffled)
    assert not torch.equal(moments.paired, moments.shuffled)

    result = state.finish()
    audit = result.summary
    assert sum(v["singleton_rows"] for v in audit["views"].values()) == singleton_count
    assert sum(v["moved_rows"] for v in audit["views"].values()) == shuffle_rows
    assert all(v["prompts"] == 16 for v in audit["views"].values())
    for name, exact in (("weighted_covector_energy", energy_g), ("weighted_feature_energy", energy_t),
                        ("weighted_singleton_covector_energy", singleton_g), ("weighted_singleton_feature_energy", singleton_t),
                        ("singleton_paired_frobenius", float(torch.linalg.vector_norm(explicit_singleton)))):
        assert abs(audit["fidelity"][name] - exact) < 2e-11, name

    parent_projection = result.parent @ result.parent.T
    complement = torch.eye(9, dtype=torch.float64) - parent_projection
    independent_marginal = complement @ explicit_c @ complement
    marginal_target = torch.linalg.eigh(independent_marginal).eigenvectors[:, -2:]
    near(result.marginal @ result.marginal.T, marginal_target @ marginal_target.T)
    for basis, expected in ((result.paired, true_gradient), (result.shuffled, explicit_shuffled)):
        near(basis @ (basis.T @ expected), complement @ expected)
    for name in ("parent", "paired", "shuffled", "marginal"):
        basis = getattr(result, name)
        near(basis.T @ basis, torch.eye(2, dtype=torch.float64))
        for col in basis.T:
            assert col[col.abs().argmax()] > 0
        if name != "parent":
            near(basis.T @ result.parent, torch.zeros((2, 2), dtype=torch.float64))
    assert all(audit["spectra"][arm]["achieved_rank"] == 2 for arm in ("paired", "shuffled"))
    json.dumps(audit, sort_keys=True, allow_nan=False)
    fails(state.finish, ValueError, "already attempted")

    _, unchunked = setup(chunk=1024)
    for prompt in random_prompts():
        unchunked.add_prompt(*prompt)
    alternative = unchunked.read_moments()
    near(moments.paired, alternative.paired)
    near(moments.marginal, alternative.marginal)
    near(moments.shuffled, alternative.shuffled)
    independent = unchunked.finish()
    for name in ("parent", "paired", "shuffled", "marginal"):
        a, b = getattr(result, name), getattr(independent, name)
        near(a @ a.T, b @ b.T)


def hard_stops():
    first = roster()[0].id
    positions = torch.tensor([0, 8, 16])
    t = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
    axes = torch.eye(9, dtype=torch.float64)
    for invalid_role in ("optimizer", "development", "held"):
        fails(lambda: setup(role=invalid_role), ValueError, "authorized basis")
    fails(lambda: setup(register=roster()[:-1] + (roster()[0],)), ValueError, "independent 8+8")
    _, state = setup()
    fails(state.finish, ValueError, "not every")
    fails(lambda: state.add_prompt(first, "R", positions, t, axes[2:5]), ValueError, "sealed roster")
    fails(lambda: state.add_prompt(first, "I", positions[[1, 0, 2]], t, axes[2:5]), ValueError, "causal")
    wrong_covector_shape = axes[2:5, :8]
    fails(lambda: state.add_prompt(first, "I", positions, t, wrong_covector_shape), ValueError, "finite paired")
    poison = t.clone()
    poison[0, 0] = float("nan")
    fails(lambda: state.add_prompt(first, "I", positions, poison, axes[2:5]), ValueError, "finite paired")
    for family in roster():
        for view in VIEWS:
            state.add_prompt(family.id, view, positions, t, axes[2:5])
    tied = fails(state.finish, ConstructionStop, "ambiguous_marginal_eigengap")
    assert tied.summary["spectra"]["marginal"]["relative_boundary_gap"] == 0.
    assert tied.summary["fidelity"]["real_shuffled_moment_rms_difference"] == 0.
    assert tied.summary["views"]["R"]["singleton_rows"] == 48

    _, parent_only = setup()
    for family in roster():
        for view in VIEWS:
            parent_only.add_prompt(family.id, view, positions, t, axes[[0, 1, 0]])
    impossible = fails(parent_only.finish, ConstructionStop, "unresolved_paired_rank")
    assert impossible.summary["spectra"]["paired"]["achieved_rank"] == 0

    repeated = torch.tensor([0, 1, 2])
    perm, singleton = permutation_fixture(first, "I", repeated)
    assert len(singleton) == 0
    assert perm.tolist() in ([1, 2, 0], [2, 0, 1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    replay_and_autograd()
    hard_stops()
    print("streamed basis: autograd, covariance, derangement, BF16 intake, chunk replay, rank and boundary gates passed")
