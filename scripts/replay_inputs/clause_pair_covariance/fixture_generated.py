"""Exact geometry, pairing, and reduced-size custody checks on invented fixture seeds."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np
import torch

import run_generated as study


def family_fixture():
    a = torch.tensor([.5, -.7, 1.0, -1.4])
    b = torch.tensor([1.2, .5, -.7, -1.3])
    x, y = torch.zeros(4, study.DIM), torch.zeros(4, study.DIM)
    x[:, 0], y[:, 1] = a, b
    stock = torch.tensor([.2, .7, 0., -.1])
    return study.Families(x, y, torch.sign(a * b), stock), a, b


def test_geometry():
    families, a, b = family_fixture()
    projections = torch.zeros(2, study.RANK, study.DIM)
    projections[0, :, 0] = torch.tensor([1., -1., 1., -1.])
    projections[1, :, 1] = torch.tensor([1., -1., -1., 1.])
    product, silu, square = (study.Branch(arm, projections) for arm in study.ARMS)
    for branch in (product, silu, square):
        assert sum(parameter.numel() for parameter in branch.parameters()) == 68
        branch.calibrate(families)
        stock = (families.target * families.stock)[:, None].expand(-1, 2)
        assert torch.equal(branch.paired_margins(families), stock)
        expected_scale = branch.pair_features(families.x, families.y).square().mean(dim=(0, 1)).sqrt()
        assert torch.equal(expected_scale, branch.scale)

    # For one paired candidate feature, square polarization is a scaled product.
    product_hidden = product.pair_features(families.x, families.y)
    square_hidden = square.pair_features(families.x, families.y)
    torch.testing.assert_close(product_hidden[:, 0, 0], a * b / 2)
    assert torch.equal(product_hidden[:, 0], product_hidden[:, 1])
    torch.testing.assert_close(square_hidden, 8 * product_hidden, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(square_hidden / square.scale, product_hidden / product.scale, atol=2e-6, rtol=2e-6)
    silu_even = silu.pair_features(families.x, families.y)[:, :, :2].sum(dim=-1)
    target = families.target[:, None].expand(-1, 2)
    assert torch.equal(silu_even.sign(), target)
    torch.testing.assert_close(silu_even[:, 0], silu_even[:, 1])

    with torch.no_grad():
        product.output_weight.copy_(torch.tensor([.5, .5, 0., 0.]))
    original = product.paired_margins(families)
    swapped = product.paired_margins(families, swap_partners=True)
    torch.testing.assert_close(original + swapped, 2 * stock)
    assert torch.equal(original[:, 0], original[:, 1]) and torch.equal(swapped[:, 0], swapped[:, 1])
    assert torch.equal(study.strict_outcomes(product, families, swap_partners=True), (swapped > 0).all(dim=-1))
    tie_only = study.Families(families.x, families.y, families.target, torch.zeros_like(families.stock))
    assert not study.strict_outcomes(square, tie_only).any()


def test_role_and_pairing():
    latent = study.latent_directions()
    pair = study.generate(3456, "invented-fixture-one", 33, .60, latent)
    replay = study.generate(3456, "invented-fixture-one", 33, .60, latent)
    separate = study.generate(3456, "invented-fixture-two", 33, 1.20, latent)
    assert replay.digest() == pair.digest() != separate.digest()
    a, b = pair.x @ latent[0], pair.y @ latent[1]
    assert torch.equal((a * b).sign(), pair.target)
    assert bool(((.5 <= a.abs()) & (a.abs() <= 1.5) & (.5 <= b.abs()) & (b.abs() <= 1.5)).all())
    # Role separation divides all streams, including stock, not only the nuisance scale.
    assert not torch.equal(pair.stock, separate.stock)
    toy_differences = np.array([[[1, -1], [0, 0], [0, 0], [-1, 1]],
                                [[0, 0], [1, -1], [1, -1], [0, 0]]], dtype=np.int8)
    by_fit, mean, radius = study.primary_statistics(toy_differences, draws=256)
    np.testing.assert_array_equal(by_fit, [[0., 0.], [.5, -.5]])
    np.testing.assert_array_equal(mean, [.25, -.25])
    assert radius > 0 and study.primary_statistics(toy_differences[:, :, ::-1], draws=256)[2] == radius


def test_held_lock_fixture():
    # Small synthetic settings, away from every registered seed and count.
    with patch.multiple(study, SEEDS=(139, 198), AGES=(1, 2, 3, 4), TRAIN_FAMILIES=16, HELD_FAMILIES=13,
                        BATCH=4, DRAWS=80, MIN_POSITIVE=2, LATENT_SEED=701), TemporaryDirectory() as scratch:
        root = Path(scratch)
        authority = root / "fit-checkpoints"
        pin = study.fit(authority)
        assert (authority.stat().st_mode & 0o777) == 0o700
        for checkpoint in authority.glob("*.pt"):
            assert (checkpoint.stat().st_mode & 0o777) == 0o600
        report = root / "out.safe.json"
        study.held(authority, pin, report)
        receipt = json.loads(report.read_text())
        assert receipt["seeds"] == [139, 198] and receipt["train_families_per_fit"] == 16
        assert receipt["shifted_age256_primary"]["draws"] == 80
        assert all(role["families_per_fit"] == 13 for role in receipt["roles"].values())
        assert "fixed_product_partner_swap" not in receipt["roles"]["id"]["pooled_strict_counts_by_age"]["4"]
        assert "fixed_product_partner_swap" in receipt["roles"]["shifted"]["pooled_strict_counts_by_age"]["4"]
        assert study.held(authority, pin, root / "second.safe.json") == study.sha256(report.read_bytes())

        checkpoint = authority / study.checkpoint_name(198, "context_square", 4)
        with checkpoint.open("ab") as handle:
            handle.write(b"tamper")
        unopened = root / "should-not-be-written.safe.json"
        with patch.object(study, "generate", side_effect=AssertionError("held data generated before all-fit verification")):
            try:
                study.held(authority, pin, unopened)
            except ValueError as error:
                assert "Authenticated bytes do not match" in str(error)
            else:
                raise AssertionError("tampered checkpoint admitted")
        assert not unopened.exists()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test_geometry()
    test_role_and_pairing()
    test_held_lock_fixture()
    print("Generated clause-pair geometry and custody fixtures passed")
