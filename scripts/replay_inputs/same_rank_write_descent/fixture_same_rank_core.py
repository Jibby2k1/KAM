"""Invented basis calibration and optimizer checks, with no model weights or datasets."""

import argparse
import math

import torch
from torch import nn

from same_rank_core import (BasisStop, SameRankUp, TrainBankPair, analytic_coefficient_gradient,
                            scalar_sgd_step, train_only_bases)


RNG = torch.Generator(device="cpu").manual_seed(733761)
DTYPE = torch.float64


def draw(*shape):
    return torch.randn(shape, generator=RNG, dtype=DTYPE)


def exact_words(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.detach().contiguous().view(torch.uint8), b.detach().contiguous().view(torch.uint8))


def require_raises(operation, error, expected):
    try:
        operation()
    except error as exc:
        assert expected in str(exc), exc
    else:
        raise AssertionError(f"inadmissible geometry passed: {expected}")


def axis_banks():
    e = torch.eye(16, dtype=DTYPE)
    up = e[:2].T
    basis_cases = [TrainBankPair(0, torch.stack((4 * e[2] + 30 * e[0], 2 * e[3])), e[4:6]),
                   TrainBankPair(1, torch.stack((2 * e[2], 2 * e[3])), e[4:6]),
                   TrainBankPair(1, torch.stack((2 * e[2], 2 * e[3])), e[4:6])]
    return e, up, basis_cases


def test_basis():
    e, up, cases = axis_banks()
    bases = train_only_bases(up, cases, random_seed=89)
    again = train_only_bases(up, cases, random_seed=89)
    distinct = train_only_bases(up, cases, random_seed=90)
    assert bases.summary["solver"] == "thin_qr_signed_row_span"
    assert bases.summary["basis_articles_by_width"] == [1, 2]
    assert math.isclose(bases.summary["largest_contrast_eigenvalue"], 5.)
    assert math.isclose(bases.summary["retained_boundary_eigenvalue"], 2.)
    assert math.isclose(bases.summary["relative_boundary_gap"], .4)
    assert bases.summary["positive_modes_above_floor"] == 2
    assert exact_words(bases.steered, again.steered)
    assert exact_words(bases.random_complement, again.random_complement)
    assert not torch.allclose(bases.random_complement @ bases.random_complement.T,
                              distinct.random_complement @ distinct.random_complement.T)
    torch.testing.assert_close(e[2:4].T @ e[2:4], bases.steered @ bases.steered.T, atol=1e-12, rtol=0.)
    torch.testing.assert_close(up.T @ bases.random_complement, torch.zeros((2, 2), dtype=DTYPE))

    # Repeating rows raises matrix shape past the ambient width. It preserves
    # each original family's second moment and its weight in the comparison.
    copies = [TrainBankPair(row.width_band, row.witness.repeat(4, 1), row.editorial.repeat(4, 1)) for row in cases]
    dense = train_only_bases(up, copies, random_seed=89)
    assert dense.summary["solver"] == "ambient_signed_covariance"
    torch.testing.assert_close(bases.steered @ bases.steered.T, dense.steered @ dense.steered.T, atol=1e-12, rtol=0.)
    assert math.isclose(bases.summary["relative_boundary_gap"], dense.summary["relative_boundary_gap"], abs_tol=1e-12)

    balanced_constant = [TrainBankPair(band, e[2:5], e[5:8]) for band in (0, 1)]
    require_raises(lambda: train_only_bases(up, balanced_constant, random_seed=0), BasisStop, "ambiguous_contrast_boundary")
    null = [TrainBankPair(band, e[2:5], e[2:5]) for band in (0, 1)]
    require_raises(lambda: train_only_bases(up, null, random_seed=0), BasisStop, "too_few_positive_contrast_modes")
    require_raises(lambda: train_only_bases(up * 0., cases, random_seed=0), BasisStop, "unresolved_parent_rank")
    require_raises(lambda: train_only_bases(up, cases[:1], random_seed=0), BasisStop, "missing_basis_construction_width")
    require_raises(lambda: train_only_bases(up, cases, random_seed=-1), ValueError, "registered integer seed")
    bad = [*cases, TrainBankPair(1, e[:2], e[2:3])]
    require_raises(lambda: train_only_bases(up, bad, random_seed=0), ValueError, "equal row count")
    return bases


def test_operator(bases):
    stock = draw(16, 2)
    read, target = draw(7, 2), draw(7, 16)
    in_span, steered = (SameRankUp(stock, basis, coefficient_dtype=DTYPE)
                        for basis in (bases.in_span, bases.steered))
    # At zero, same routes enjoy exactly the same native output.
    assert exact_words(in_span(read), steered(read))
    b = bases.steered
    r = torch.linalg.qr(draw(2, 2), mode="reduced")[0]
    changed = SameRankUp(stock, b @ r, coefficient_dtype=DTYPE)
    start = draw(2, 2) / 19.
    with torch.no_grad():
        steered.coefficient.copy_(start)
        changed.coefficient.copy_(r.T @ start)
    for step in range(4):
        actual = steered(read)
        reference = changed(read)
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
        g = actual.detach() - target
        ((actual - target).square().sum() / 2.).backward()
        ((reference - target).square().sum() / 2.).backward()
        expected = analytic_coefficient_gradient(b, read, g)
        torch.testing.assert_close(steered.coefficient.grad, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(changed.coefficient.grad, r.T @ expected, atol=1e-12, rtol=1e-12)
        if step == 0:
            direction = draw(2, 2)
            base = steered.coefficient.detach()
            def objective(a):
                return (read @ (stock + b @ a).T - target).square().sum() / 2.
            difference = (objective(base + 1e-5 * direction) - objective(base - 1e-5 * direction)) / (2e-5)
            torch.testing.assert_close(difference, (expected * direction).sum(), atol=2e-8, rtol=2e-8)
        before = steered.real_weight().detach().clone()
        update = scalar_sgd_step(steered, rate=0.03, max_grad_norm=0.4)
        update_changed = scalar_sgd_step(changed, rate=0.03, max_grad_norm=0.4)
        assert update["clip_multiplier"] < 1. and math.isclose(update["clip_multiplier"], update_changed["clip_multiplier"])
        expected_delta = -0.03 * update["clip_multiplier"] * b @ expected
        torch.testing.assert_close(steered.real_weight() - before, expected_delta, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(steered.real_weight(), changed.real_weight(), atol=1e-12, rtol=1e-12)
        assert torch.linalg.matrix_rank(steered.real_weight()) == 2
    assert tuple(dict(steered.named_parameters())) == ("coefficient",)
    require_raises(lambda: scalar_sgd_step(steered, rate=0.03, max_grad_norm=0.4), ValueError, "fresh finite")


def test_native_boundary(bases):
    stock = nn.Linear(2, 16, bias=False, dtype=torch.bfloat16)
    values = draw(16, 2).bfloat16()
    values[0, 0] = -0.
    with torch.no_grad():
        stock.weight.copy_(values)
    read = draw(3, 5, 2).bfloat16()
    residual = draw(3, 5, 16).bfloat16()
    replacement = SameRankUp.from_linear(stock, bases.steered)
    assert exact_words(replacement.effective_weight(), stock.weight)
    assert exact_words(residual + replacement(read).to(residual.dtype), residual + stock(read).to(residual.dtype))
    (replacement(read).float() - 1.).square().mean().backward()
    assert bool(replacement.coefficient.grad.abs().sum() > 0.) and stock.weight.grad is None
    before = replacement.stock_weight.clone()
    scalar_sgd_step(replacement, rate=0.125, max_grad_norm=1.)
    assert exact_words(replacement.stock_weight, before)
    assert not exact_words(replacement.effective_weight(), stock.weight)
    # FP64 stock is not rounded at A=0 even if the correction trains in FP32.
    mixed = SameRankUp(draw(16, 2), bases.steered)
    assert exact_words(mixed.effective_weight(), mixed.stock_weight)
    require_raises(lambda: SameRankUp.from_linear(nn.Linear(2, 16), bases.steered), ValueError, "bias-free")


def test_public_adapter():
    # Opt-in import of repo implementation only. This creates random adapters
    # and does not invoke a model loader or read any checkpoint.
    from kam_adapter_preservation import LLAMA_ID
    from kam_live_token_factorial import LiveTokenAdapter
    from kam_pretrained_adapters import WIDTH

    assert LLAMA_ID == "meta-llama/Meta-Llama-3-8B-Instruct"
    e = torch.eye(2 * WIDTH, dtype=DTYPE)
    for route in ("soft-linear", "top4-linear", "top4-silu"):
        adapter = LiveTokenAdapter(2 * WIDTH, route, seed=67).bfloat16().requires_grad_(False)
        base = draw(2 * WIDTH, WIDTH).bfloat16() / 16
        x = draw(1, 7, 2 * WIDTH).bfloat16()
        with torch.no_grad():
            adapter.up.weight.copy_(base)
            expected = adapter(x)
        adapter.up = SameRankUp.from_linear(adapter.up, e[:, :WIDTH])
        observed = adapter(x)
        assert exact_words(expected, observed)
        observed.float().square().mean().backward()
        assert bool(adapter.up.coefficient.grad.abs().sum() > 0.)
    print("generated public LiveTokenAdapter up substitution preserved BF16 stock for three routes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public-adapter", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    basis = test_basis()
    test_operator(basis)
    test_native_boundary(basis)
    if args.public_adapter:
        test_public_adapter()
    print("generated basis, gradient, gauge, rank, and exact inherited BF16 words passed")
