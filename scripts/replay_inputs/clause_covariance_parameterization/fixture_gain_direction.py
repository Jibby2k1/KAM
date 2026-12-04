"""Invented direction/magnitude and archival staging checks only."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import replay_gain_direction as study

PARAM_PATH = Path('/private/tmp/kam-dec03/clause-covariance-parameterization/run_parameterization.py')
REFERENCE_PATH = Path('/private/tmp/kam-dec01-public.qux912/scripts/replay_inputs/clause_length_transfer/run_generated.py')


def reject(fn, expected):
    try:
        fn()
    except ValueError as error:
        assert expected in str(error)
    else:
        raise AssertionError('Malformed retest input was accepted')


def fixture_words(matrix, target, stock, d):
    unit, norms, details = study.geometry(matrix, torch.eye(2, dtype=torch.float64))
    borrowed = study.borrow_magnitudes(matrix, unit, norms)
    keys = torch.arange(3)
    assert torch.equal(borrowed[keys, keys], matrix)
    raw = torch.einsum('nwxy,ijxy->ijnw', d, borrowed)
    directional = torch.einsum('nwxy,ixy->inw', d, unit)
    signed = (raw + stock[None, None, :, None]) * target[None, None, :, None]
    return details, study.describe_readouts(signed[keys, keys], raw, directional, signed, norms, target, stock,
                                            d.flatten(2).norm(dim=-1))


def test_algebra_and_zeros():
    d = torch.zeros((3, 2, 2, 2), dtype=torch.float64)
    d[:, :, 0, 1] = torch.tensor([1., -1., 0.], dtype=torch.float64)[:, None]
    d[:, :, 1, 0] = torch.tensor([-1., 1., 0.], dtype=torch.float64)[:, None]
    matrix = torch.zeros(3, 2, 2, dtype=torch.float64)
    matrix[:, 0, 1] = torch.tensor([2., .25, -4.], dtype=torch.float64)
    stock = torch.tensor([-.5, .7, 0.], dtype=torch.float64)
    target = torch.tensor([1., -1., 1.], dtype=torch.float64)
    geom, stats = fixture_words(matrix, target, stock, d)
    assert geom['frozen_factors']['signed_teacher_cosine'] == 1. and geom['direct_matrix']['signed_teacher_cosine'] == -1.
    row = stats['arm_readouts']['frozen_factors']
    assert row['native_full_readout']['strict_correct'] == 0
    assert row['borrowed_norm_with_stock']['full']['strict_correct'] == 2
    assert row['stock_free_direction_only']['tied_layout_words'] == 2
    assert all(row['borrowed_norm_with_stock'][mode]['stock_free_signed_word_disagreements_with_unit_direction'] == 0
               for mode in study.ARMS)
    expected = stats['contrasts']['frozen_factors']
    assert expected['fp64_full_minus_alternative_diagonal_strict_count'] == 2
    assert expected['alternative_borrows_full_norm_delta_count'] == 2
    assert expected['remaining_full_direction_advantage_at_full_norm_count'] == 0
    assert expected['direction_norm_interaction_count'] == 0
    assert stats['contrasts']['direct_matrix']['fp64_full_minus_alternative_diagonal_strict_count'] == 2

    matrix[-1] = 0
    geom, zero = fixture_words(matrix, target, stock, d)
    assert geom['direct_matrix']['signed_teacher_cosine'] is None
    assert zero['arm_readouts']['direct_matrix']['stock_free_direction_only']['tied_layout_words'] == 6
    assert zero['arm_readouts']['direct_matrix']['borrowed_norm_with_stock']['direct_matrix']['defined']
    assert not zero['arm_readouts']['direct_matrix']['borrowed_norm_with_stock']['full']['defined']
    assert not zero['arm_readouts']['full']['borrowed_norm_with_stock']['direct_matrix']['defined']
    assert not zero['contrasts']['direct_matrix']['exchange_defined']


def test_native_boundary():
    native = torch.tensor([[1e-8, .5], [0., 0.]], dtype=torch.float64)
    fp64 = torch.tensor([[-1e-8, .5], [0., -1e-8]], dtype=torch.float64)
    stats = study.native_parity(native, fp64)
    assert stats['all_within_margin_allowance'] and not stats['all_strict_families_equal']
    assert stats['matched_strict_families'] == 1 and stats['raw_tie_status_mismatch_layouts'] == 1
    reject(lambda: study.native_parity(native, fp64 + .001), 'exceeded the frozen native allowance')


def test_candidate_marginals(parameterization, reference):
    panel = reference.make_panel(719, 'invented:marginal-check', (3, 4, 6), 13,
                                 reference.directions(), train=False)
    probe = parameterization.DirectMatrix(reference.DIM).double()
    interactions = study.family_interaction(probe, panel)
    torch.testing.assert_close(interactions[:, 0], interactions[:, 1], rtol=0, atol=1e-14)
    changed = panel.values.clone()
    changed[0, 1, 0, -1] += 1
    reject(lambda: study.family_interaction(probe, replace(panel, values=changed)), 'Candidate B vector marginals changed')


def test_independent_archives(parameterization, reference):
    with TemporaryDirectory() as scratch, \
         patch.multiple(reference, AGES=(8, 16, 24, 32), BATCH=8, TRAIN_FAMILIES=32, HELD_PER_LENGTH=13, LATENT_SEED=129), \
         patch.multiple(parameterization, DEV_SEEDS=(211, 212), MAIN_SEEDS=(219, 220), BOOTSTRAP_DRAWS=50):
        tmp = Path(scratch)
        dev, main_roots = tmp / 'dev', (tmp / 'main', tmp / 'main-replay')
        selection = tmp / 'selection.private.json'
        original_paths = (tmp / 'original.safe.json', tmp / 'original-replay.safe.json')
        dev_pin = parameterization.fit_stage(reference, 'dev-fit', dev, parameterization.DEV_SEEDS,
                                             parameterization.config_grid(None), None)
        choice = parameterization.dev_select(reference, dev, dev_pin, selection)
        rates = parameterization.open_selection(reference, selection, choice)
        configs = parameterization.config_grid(rates)
        fit_pins = [parameterization.fit_stage(reference, 'main-fit', root, parameterization.MAIN_SEEDS, configs, choice)
                    for root in main_roots]
        assert fit_pins[0] == fit_pins[1]
        original_pins = [parameterization.held(reference, root, pin, selection, choice, output) for root, pin, output in
                         zip(main_roots, fit_pins, original_paths, strict=True)]
        assert original_pins[0] == original_pins[1]
        with patch.multiple(study, MAIN_FIT_SHA256=fit_pins[0], DEV_CHOICE_SHA256=choice,
                            ORIGINAL_AGGREGATE_SHA256=original_pins[0]):
            chosen, latent, models = study.open_sources(parameterization, reference, selection, main_roots, original_paths)
            fits, summary = study.diagnostics(parameterization, reference, chosen, latent, models)
            assert fits == study.diagnostics(parameterization, reference, chosen, latent, models)[0]
            assert set(summary) == {'selected', 'common_0p015'} and len(fits) == 2
            assert summary['selected']['roles']['unseen']['checkpoints']['32']['pooled']['families'] == 78
            for mode in summary.values():
                for role in mode['roles'].values():
                    for row in role['early_equal_age_mean_accuracy_differences']['pooled'].values():
                        assert abs(row['alternative_borrows_full_norm_delta'] + row['remaining_full_direction_advantage_at_full_norm']
                                   - row['fp64_full_minus_alternative_diagonal_strict']) < 1e-15
            weights = main_roots[1] / parameterization.name(220, 'direct_matrix', .015, 32)
            with weights.open('ab') as out:
                out.write(b'tampered')
            with patch.object(reference, 'make_panel', side_effect=AssertionError('Opened a pre-lock panel')):
                reject(lambda: study.open_sources(parameterization, reference, selection, main_roots, original_paths),
                       'Pinned SHA-256 differs')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parameterization = study.load_parameterization(PARAM_PATH)
    reference = parameterization.parent_runner(REFERENCE_PATH)
    test_algebra_and_zeros()
    test_native_boundary()
    test_candidate_marginals(parameterization, reference)
    test_independent_archives(parameterization, reference)
    print('Invented direction swaps, ties, native tolerance, and independent archive checks passed')
