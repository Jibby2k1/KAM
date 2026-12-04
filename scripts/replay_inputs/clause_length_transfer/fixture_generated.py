"""Invented-only geometry, matching, and fit-custody checks."""

from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import run_generated as run


def test_teacher():
    a = torch.tensor([1., 2., 4., 8., 9.], dtype=torch.float64)
    b = torch.tensor([4., -2., 1., -3., 7.], dtype=torch.float64)
    perm = b[torch.tensor([2, 1, 4, 0, 3])]
    score = run.teacher(a, b)
    torch.testing.assert_close(score, run.teacher(a + 20, b - 11), atol=2e-14, rtol=0)
    covariance_from_square = ((a + b).var(correction=0) - (a - b).var(correction=0)) * math.sqrt(len(a)) / 4
    torch.testing.assert_close(score, covariance_from_square, atol=2e-14, rtol=0)
    delta = score - run.teacher(a, perm)
    direct = (a * (b - perm)).sum() / math.sqrt(len(a))
    square = ((a + b).square() - (a + perm).square()).sum() / (2 * math.sqrt(len(a)))
    torch.testing.assert_close(delta, direct, atol=2e-14, rtol=0)
    torch.testing.assert_close(delta, square, atol=2e-14, rtol=0)
    n = len(a)
    integers = (n * a.long() - a.long().sum(), n * b.long() - b.long().sum())
    all_partner_translations = [(integers[0] * integers[1].roll(shift)).sum().item() for shift in range(n)]
    assert sum(all_partner_translations) == 0 and any(all_partner_translations)


def check_panel(panel, lengths, *, train):
    q = len(run.GAP_BINS)
    unique = set()
    for n in lengths:
        rows = panel.length == n
        first = panel.values[rows, :, :n]
        second = panel.relabeled_values()[rows, :, :n]
        assert torch.equal(first[:, 0, :, :run.DIM], first[:, 1, :, :run.DIM])
        assert not (first == second).flatten(1).all(dim=1).any()
        a, b = first.split(run.DIM, dim=-1)
        assert not (b[:, 0] == b[:, 1]).flatten(1).all(dim=1).any()
        key = b[..., 0].argsort(dim=-1, stable=True)
        b_sorted = b.gather(2, key[..., None].expand_as(b))
        assert torch.equal(b_sorted[:, 0], b_sorted[:, 1])
        truth = panel.target[rows].double()
        latent = run.directions().double()
        score = run.teacher(a.double() @ latent[0], b.double() @ latent[1])
        delta = score[:, 0] - score[:, 1]
        assert torch.equal(torch.sign(delta), truth)
        torch.testing.assert_close(delta.abs(), panel.oracle_gap[rows], atol=2e-6, rtol=0)
        for row in first:
            unique.add(run.tensor_digest(row))
        assert torch.equal(panel.valid[rows].sum(dim=1), torch.full((int(rows.sum()),), n))
        counts = []
        for bin_id, (lo, hi) in enumerate(run.GAP_BINS):
            hit = panel.gap_bin[rows] == bin_id
            counts.append(int(hit.sum()))
            gap = panel.oracle_gap[rows][hit]
            assert bool((gap >= lo).all()) and bool((gap <= hi if bin_id == q - 1 else gap < hi).all())
            assert truth[hit].sum().abs().item() <= 1
        if not train:
            assert max(counts) - min(counts) <= 1
    assert len(unique) == len(panel.target)
    if train:
        for prefix in (11, len(panel.target) - 3, len(panel.target)):
            counts = [int(((panel.length[:prefix] == length) & (panel.gap_bin[:prefix] == b)).sum())
                      for length in lengths for b in range(q)]
            assert max(counts) - min(counts) <= 1


def test_models():
    latent = run.directions()
    panel = run.make_panel(8345, "fixture:train", (3, 4, 6), 61, latent, train=True).take(slice(0, 18))
    stock = panel.target * panel.stock
    for arm in run.ARMS:
        model = run.new_model(arm, 8345)
        assert sum(parameter.numel() for parameter in model.parameters()) == 270
        assert torch.equal(run.margins(model, panel, panel.values), stock)
        assert torch.equal(run.margins(model, panel, panel.relabeled_values()), stock)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=.001)
        run.train_update(model, optimizer, panel)
        assert bool((model.out != 0).any())
        first = run.margins(model, panel, panel.values)
        second = run.margins(model, panel, panel.relabeled_values())
        torch.testing.assert_close(first, second, atol=2e-6, rtol=0)
        corrupted_pads = panel.values.masked_fill(~panel.valid[:, None, :, None], 20000)
        torch.testing.assert_close(first, run.margins(model, panel, corrupted_pads), atol=0, rtol=0)
        assert torch.equal(run.strict_score(model, panel), (first > 0) & (second > 0))
        tied = replace(panel, stock=torch.zeros_like(panel.stock))
        assert not run.strict_score(run.new_model(arm, 8345), tied).any()
    covariance = run.new_model("covariance", 8345).double()
    with torch.no_grad():
        covariance.out.copy_(torch.linspace(-1., 1., run.RANK, dtype=torch.float64))
    x = panel.values[:, 0].double()
    translations = torch.linspace(-3, 4, 2 * run.DIM, dtype=torch.float64)
    torch.testing.assert_close(covariance(x, panel.valid), covariance(x + translations, panel.valid), atol=1e-12, rtol=0)


def test_fit_lock():
    with patch.multiple(run, SEEDS=(137, 192), AGES=(8, 16, 24, 32), BATCH=8, TRAIN_FAMILIES=32,
                        HELD_PER_LENGTH=14, DRAWS=84, LATENT_SEED=136), TemporaryDirectory() as tmp:
        home = Path(tmp) / "fit"
        pin = run.fit(home)
        latent, models = run.open_fit(home, pin)
        seen, seen_differences, _ = run.evaluate_role("toy-seen", run.TRAIN_LENGTHS, latent, models)
        shifted, shifted_differences, _ = run.evaluate_role("toy-shifted", run.SHIFTED_LENGTHS, latent, models)
        assert seen_differences.shape == shifted_differences.shape == (2, 3, 14, 4)
        assert seen["family_count_per_fit_and_length"] == shifted["family_count_per_fit_and_length"] == 14
        digest = run.evaluate(home, pin, Path(tmp) / "summary.safe.json")
        assert run.evaluate(home, pin, Path(tmp) / "replay.safe.json") == digest
        receipt = json.loads((Path(tmp) / "replay.safe.json").read_text())
        assert receipt["unseen_covariance_minus_self_attention"]["bootstrap"]["draws"] == 84
        assert home.stat().st_mode & 0o777 == 0o700
        damaged = home / run.checkpoint_name(192, "self_attention", 32)
        assert damaged.stat().st_mode & 0o777 == 0o600
        with damaged.open("ab") as file:
            file.write(b"tamper")
        with patch.object(run, "make_panel", side_effect=AssertionError("Generated a role before fit authentication")):
            try:
                run.evaluate(home, pin, Path(tmp) / "unauthorized.safe.json")
            except ValueError as error:
                assert "Pinned bytes differ" in str(error)
            else:
                raise AssertionError("Damaged fit checkpoint was admitted")


def test_paired_bootstrap():
    labels = np.broadcast_to([0, 0, 1, 1, 2, 2], (2, 3, 6))
    ordinal = np.arange(2 * 3 * 6).reshape(2, 3, 6)
    differences = np.stack([(ordinal + phase) % 3 - 1 for phase in (0, 0, 1, 2)], axis=-1).astype(np.int8)
    by_fit, estimate, radius = run.paired_intervals(differences, labels, draws=71)
    np.testing.assert_allclose(by_fit[:, 0], differences[:, :, :, :3].mean(axis=(1, 2, 3)), atol=1e-15)
    np.testing.assert_allclose(by_fit[:, 1], differences[:, :, :, 3].mean(axis=(1, 2)), atol=1e-15)
    rng = np.random.Generator(np.random.PCG64(run.BOOTSTRAP_SEED))
    bootstrap = np.zeros((71, 4))
    for fit in range(2):
        for length in range(3):
            for gap in range(3):
                sampled = rng.integers(2, size=(71, 2), dtype=np.int32)
                cell = differences[fit, length][labels[fit, length] == gap]
                bootstrap += cell[sampled, :].sum(axis=1)
    bootstrap /= 2 * 3 * 6
    two = np.column_stack((bootstrap[:, :3].mean(axis=1), bootstrap[:, 3]))
    explicit = np.quantile(np.abs(two - estimate).max(axis=1), .95, method="higher")
    np.testing.assert_allclose(radius, explicit, atol=1e-15)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    test_teacher()
    dirs = run.directions()
    small_train = run.make_panel(7347, "invented-fixture:train", (3, 4, 6), 57, dirs, train=True)
    small_held = run.make_panel(7347, "invented-fixture:held", (8, 12, 16), 11, dirs, train=False)
    assert small_train.digest() == run.make_panel(7347, "invented-fixture:train", (3, 4, 6), 57, dirs, train=True).digest()
    check_panel(small_train, (3, 4, 6), train=True)
    check_panel(small_held, (8, 12, 16), train=False)
    test_models()
    test_paired_bootstrap()
    test_fit_lock()
    print("Invented clause length geometry, matched architectures, and fit lock passed")
