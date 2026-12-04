"""Invented-only checks of shared scores, optimizer choices, and four phase locks."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import run_parameterization as run

REFERENCE_PATH = Path('/private/tmp/kam-dec01-public.qux912/scripts/replay_inputs/clause_length_transfer/run_generated.py')


def reject(f, contains):
    try:
        f()
    except ValueError as error:
        assert contains in str(error)
    else:
        raise AssertionError('Malformed authority was accepted')


def test_equivalence(reference):
    panels = reference.make_panel(729, 'invented:geometry', (3, 4, 6), 41, reference.directions(), train=True)
    model, frozen, direct = (run.new_model(reference, arm, 729) for arm in run.ARMS)
    expected = ((270, 270), (270, 30), (16, 16))
    assert [tuple(run.model_counts(arm).values()) for arm in (model, frozen, direct)] == list(expected)
    assert torch.equal(model.left, frozen.left) and torch.equal(model.right, frozen.right)
    stock_only = {key: arm for key, arm in zip(run.ARMS, (model, frozen, direct), strict=True)}
    assert run.verify_stock_start(reference, stock_only, panels) == 82
    assert run.effective_dictionary_rank(frozen)['rank'] == 16
    zero_stock = replace(panels, stock=torch.zeros_like(panels.stock))
    assert all(not run.strict_score(reference, arm, zero_stock).any() for arm in stock_only.values())

    # An explicit factor contraction gives exactly the same score class in real arithmetic.
    model, direct = model.double(), direct.double()
    with torch.no_grad():
        model.out.copy_(torch.linspace(-.08, .19, reference.RANK, dtype=torch.float64))
        direct.matrix.copy_((model.left.T * model.out) @ model.right)
    panel64 = replace(panels, values=panels.values.double(), stock=panels.stock.double(), target=panels.target.double())
    # The reference's integer-mask square root follows the default float dtype.
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        for layout in (panel64.values, panel64.relabeled_values()):
            original = run.signed_margins(reference, model, panel64, layout)
            matrix = run.signed_margins(reference, direct, panel64, layout)
            torch.testing.assert_close(original, matrix, rtol=0, atol=2e-14)
    finally:
        torch.set_default_dtype(dtype)
    first = direct.difference(panel64.values, panel64.valid)
    other = direct.difference(panel64.relabeled_values(), panel64.valid)
    torch.testing.assert_close(first, other, rtol=0, atol=2e-14)

    original = tuple(param.detach().clone() for param in (frozen.left, frozen.right))
    optimizer = torch.optim.AdamW((param for param in frozen.parameters() if param.requires_grad), lr=.015, weight_decay=.001)
    run.train_one(reference, frozen, optimizer, panels)
    assert all(torch.equal(before, after) for before, after in zip(original, (frozen.left, frozen.right), strict=True))
    assert bool((frozen.out != 0).any())
    assert len(optimizer.param_groups[0]['params']) == 1


def test_rates():
    counts = {arm: dict.fromkeys(map(run.rate_key, run.RATES), 3) for arm in run.ARMS}
    counts['frozen_factors']['0.015'] = 2
    counts['direct_matrix']['0.045'] = 4
    expected = {'full': .015, 'frozen_factors': .005, 'direct_matrix': .045}
    assert run.select_rates(counts) == expected
    assert len(run.config_grid(expected)) == 5
    assert run.config_grid(expected).count(('full', .015)) == 1


def test_resample():
    labels = np.broadcast_to((0, 0, 1, 1, 2, 2, 2), (2, 3, 7))
    ordinal = np.arange(42).reshape(2, 3, 7)
    diffs = np.stack([(ordinal + phase) % 3 - 1 for phase in range(8)], axis=-1).reshape(2, 3, 7, 2, 4).astype(np.int8)
    by_fit, effect, radius = run.paired_intervals(diffs, labels, draws=83, groups=3)
    observed = diffs.mean(axis=(1, 2))
    manual = np.stack((observed[:, 0, :3].mean(axis=-1), observed[:, 0, 3],
                       observed[:, 1, :3].mean(axis=-1), observed[:, 1, 3]), axis=-1)
    np.testing.assert_allclose(by_fit, manual, atol=1e-14, rtol=0)
    np.testing.assert_allclose(effect, manual.mean(axis=0), atol=1e-14, rtol=0)
    rng = np.random.Generator(np.random.PCG64(run.BOOTSTRAP_SEED))
    totals = np.zeros((83, 2, 4), dtype=np.int64)
    for fit in range(2):
        for length in range(3):
            for gap in range(3):
                cell = diffs[fit, length][labels[fit, length] == gap]
                indices = rng.integers(len(cell), size=(83, len(cell)), dtype=np.int32)
                totals += cell[indices].sum(axis=1)
    b = totals / 42
    ref = np.column_stack((b[:, 0, :3].mean(axis=-1), b[:, 0, 3], b[:, 1, :3].mean(axis=-1), b[:, 1, 3]))
    np.testing.assert_allclose(radius, np.quantile(np.abs(ref - effect).max(axis=-1), .95, method='higher'), atol=1e-14, rtol=0)


def test_phase_seals(reference):
    with patch.multiple(reference, AGES=(8, 16, 24, 32), BATCH=8, TRAIN_FAMILIES=32, HELD_PER_LENGTH=13, LATENT_SEED=1599), \
         patch.multiple(run, DEV_SEEDS=(300, 301), MAIN_SEEDS=(310, 312), BOOTSTRAP_DRAWS=57), TemporaryDirectory() as temp:
        parent = Path(temp)
        dev, main = parent / 'dev', parent / 'main'
        selection, summary = parent / 'chosen.private.json', parent / 'held.safe.json'
        grid = run.config_grid(None)
        dev_pin = run.fit_stage(reference, 'dev-fit', dev, run.DEV_SEEDS, grid, None)
        select_pin = run.dev_select(reference, dev, dev_pin, selection)
        selected = run.open_selection(reference, selection, select_pin)
        assert set(selected) == set(run.ARMS) and selection.stat().st_mode & 0o777 == 0o600
        forge = json.loads(selection.read_text())
        forge['selected_rates']['full'] = .991
        forged = parent / 'forged.private.json'
        forged_pin = reference.write_json(forged, forge, 0o600)
        reject(lambda: run.open_selection(reference, forged, forged_pin), 'does not reconstruct')
        main_pin = run.fit_stage(reference, 'main-fit', main, run.MAIN_SEEDS, run.config_grid(selected), select_pin)
        digest = run.held(reference, main, main_pin, selection, select_pin, summary)
        assert run.held(reference, main, main_pin, selection, select_pin, parent / 'repeat.safe.json') == digest
        data = json.loads(summary.read_text())
        assert data['bootstrap']['draws'] == 57 and data['main_paired_seeds'] == [310, 312]
        assert set(data['noninferiority_at_both_budgets']) == {'frozen', 'direct'}
        ag = data['selected_rate_simultaneous_estimates']
        assert len(ag) == 4 and all('simultaneous_95_interval' in result for result in ag.values())
        assert all('simultaneous_95_interval' not in row for row in data['common_rate_descriptive_estimates'].values())
        assert all(role['family_count_per_fit_and_length'] == 13 for role in (data['seen'], data['unseen']))

        for work, seed, callback in (
            (dev, 301, lambda: run.dev_select(reference, dev, dev_pin, parent / 'invalid-dev.private.json')),
            (main, 312, lambda: run.held(reference, main, main_pin, selection, select_pin, parent / 'invalid-held.safe.json')),
        ):
            checkpoint = work / run.name(seed, 'frozen_factors', .015, 32)
            with checkpoint.open('ab') as out:
                out.write(b'tamper')
            with patch.object(reference, 'make_panel', side_effect=AssertionError('Panel opened before complete phase admission')):
                reject(callback, 'Pinned SHA-256 differs')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reference = run.parent_runner(REFERENCE_PATH)
    test_equivalence(reference)
    test_rates()
    test_resample()
    test_phase_seals(reference)
    print('Invented covariance parameterizations, optimizer locks, and four-contrast bootstrap passed')
