"""Invented FP64 derivatives, strong-convexity and four-stage custody fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np
import torch

import run_convex_fit as study

PARAMETERIZATION = Path('/private/tmp/kam-dec03/clause-covariance-parameterization/run_parameterization.py')
REFERENCE = Path('/private/tmp/kam-dec01-public.qux912/scripts/replay_inputs/clause_length_transfer/run_generated.py')


def reject(action, message):
    try:
        action()
    except ValueError as error:
        assert message in str(error)
    else:
        raise AssertionError('Malformed registered evidence was accepted')


def test_derivatives_and_solutions():
    generator = torch.Generator().manual_seed(184)
    x = torch.randn(31, 16, generator=generator, dtype=torch.float64)
    offset = torch.randn(31, generator=generator, dtype=torch.float64) * .20
    weights = torch.randn(16, generator=generator, dtype=torch.float64, requires_grad=True)
    ridge = .001
    gradient, curvature = study.analytic(x, offset, weights.detach(), ridge)
    convert = lambda vector: torch.nn.functional.softplus(-(x @ vector + offset), threshold=1e9).mean() + ridge * vector.square().sum() / 2
    expected_gradient = torch.autograd.grad(convert(weights), weights)[0]
    expected_curvature = torch.autograd.functional.hessian(convert, weights)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(curvature, expected_curvature, rtol=1e-12, atol=1e-14)
    assert torch.linalg.eigvalsh(curvature)[0] >= ridge
    fit, cert = study.solve(x, offset, ridge)
    stronger, best = study.solve(x, offset, ridge, tolerance=1e-17)
    assert cert['training_objective'] - best['training_objective'] <= cert['strong_convex_objective_gap_upper_bound']
    assert torch.isfinite(stronger).all() and cert['newton_updates'] > 0
    study.independent_certificate(x, offset, fit, ridge, cert)
    reject(lambda: study.independent_certificate(x, offset, fit + .2, ridge, cert), 'Independent ridge certificate')
    reject(lambda: study.solve(x.float(), offset, ridge), 'Invalid FP64')

    zero, initial = study.solve(torch.zeros_like(x), offset, ridge)
    assert zero.norm() == 0 and initial['newton_updates'] == 0 and initial['strong_convex_objective_gap_upper_bound'] == 0
    score = study.counts_and_loss(torch.tensor([[1., 1.], [0., 1.], [-1., -1.]], dtype=torch.float64))
    assert score['families'] == 3 and score['layouts'] == 6 and score['strict_correct'] == 1
    assert score['families_with_any_tied_layout'] == score['tied_layouts'] == 1
    assert study.choose_ridge({'0.0001': 3, '0.0010': 3, '0.0100': 3}) == .001
    assert study.choose_ridge({'0.0001': 3, '0.0010': 1, '0.0100': 3}) == .0001


def test_paired_resampling():
    gap = np.broadcast_to((0, 0, 1, 1, 2, 2, 2), (2, 3, 7))
    ordinals = np.arange(42).reshape(2, 3, 7)
    differences = np.stack([(ordinals + age) % 3 - 1 for age in (0, 0, 2, 1)], axis=-1).astype(np.int8)
    by_fit, estimate, radius = study.paired_intervals(differences, gap, draws=69, groups=3)
    target = differences.mean(axis=(1, 2))
    expected = np.column_stack((target[:, :3].mean(axis=1), target[:, -1]))
    np.testing.assert_allclose(by_fit, expected, atol=1e-14)
    np.testing.assert_allclose(estimate, expected.mean(axis=0), atol=1e-14)
    rng = np.random.Generator(np.random.PCG64(study.BOOTSTRAP_SEED))
    expanded = np.zeros((69, 4), dtype=np.int64)
    for j in range(2):
        for n in range(3):
            for cell in range(3):
                rows = differences[j, n][gap[j, n] == cell]
                indices = rng.integers(len(rows), size=(69, len(rows)), dtype=np.int32)
                expanded += rows[indices].sum(axis=1)
    expanded = expanded / 42
    derived = np.column_stack((expanded[:, :3].mean(axis=1), expanded[:, -1]))
    expected_radius = np.quantile(np.abs(derived - estimate).max(axis=1), .95, method='higher')
    np.testing.assert_allclose(radius, expected_radius, atol=1e-14, rtol=0)


def test_layouts_and_stock(parameterization, reference):
    latent = reference.directions()
    families = reference.make_panel(1410, 'invented:ridge-design', (3, 4, 6), 34, latent, train=True)
    probe = parameterization.DirectMatrix(reference.DIM).double()
    selected, stock = study.training_design(probe, families)
    views, evaluation_stock = study.scoring_design(probe, families)
    rows = torch.arange(len(stock))
    torch.testing.assert_close(selected, views[rows, families.train_use_second.long()], atol=0, rtol=0)
    torch.testing.assert_close(views[:, 0], views[:, 1], atol=1e-14, rtol=0)
    assert torch.equal(stock, evaluation_stock)
    teacher = torch.outer(latent[0].double(), latent[1].double()).flatten()
    assert bool(((views @ teacher) > 0).all())


def test_source_phase(parameterization, reference):
    with TemporaryDirectory() as tiny, \
         patch.multiple(reference, AGES=(8, 16, 24, 32), TRAIN_FAMILIES=32, BATCH=8, HELD_PER_LENGTH=13, LATENT_SEED=132), \
         patch.multiple(study, DEV_SEEDS=(151, 152), MAIN_SEEDS=(161, 162), RESAMPLES=51):
        folder = Path(tiny)
        dev, main = folder / 'dev', folder / 'main'
        selection = folder / 'selection.private.json'
        prior = folder / 'prior-choice.private.json'
        prior_pin = reference.write_json(prior, {'study': 'kam-generated-covariance-parameterization-v1', 'phase': 'dev-select',
                                                 'selected_rates': {'full': .045, 'direct_matrix': .045}}, 0o600)
        with patch.object(study, 'OLD_SELECTION_SHA256', prior_pin):
            study.check_prior_rate(prior)
            dev_fit = study.fit_stage(parameterization, reference, dev, 'dev-fit', study.DEV_SEEDS, study.roster(None), None)
            choice = study.dev_select(parameterization, reference, dev, dev_fit, selection)
            chosen = study.open_selection(reference, selection, choice)
            main_fit = study.fit_stage(parameterization, reference, main, 'main-fit', study.MAIN_SEEDS, study.roster(chosen), choice)
            output = folder / 'score.safe.json'
            result = study.score_held(parameterization, reference, main, main_fit, selection, choice, output)
            assert study.score_held(parameterization, reference, main, main_fit, selection, choice, folder / 'repeat.safe.json') == result
            held = json.loads(output.read_bytes())
            assert held['validated_certificates']['checkpoints_independently_recomputed'] == 8
            assert held['adamw_rate'] == .045 and held['bootstrap']['resamples'] == 51
            cell = held['unseen']['pooled_by_age_length']['32']['pooled']['convex_ridge']
            assert cell['families'] == 78 and cell['layouts'] == 156 and cell['mean_logistic_loss'] > 0
            name = study.weight_file(162, 'convex_ridge', chosen, 32)
            cp = main / name
            state = torch.load(cp, weights_only=True)
            torch.save(state | {'coefficients': state['coefficients'] + .1}, cp)
            # Re-sign the toy byte manifest to isolate failure of the independent numerical gate.
            lock = json.loads((main / 'fit-lock.json').read_bytes())
            (main / 'fit-lock.json').unlink()
            lock['checkpoints_sha256'][name] = study.sha(cp.read_bytes())
            bad_pin = reference.write_json(main / 'fit-lock.json', lock, 0o600)
            original = reference.make_panel
            def pre_training_only(*args, **kwargs):
                assert args[1].endswith(':train'), 'Opened held role before its independent certificate'
                return original(*args, **kwargs)
            with patch.object(reference, 'make_panel', side_effect=pre_training_only):
                reject(lambda: study.score_held(parameterization, reference, main, bad_pin, selection, choice,
                                                folder / 'unauthorized.safe.json'), 'Independent ridge certificate')
            assert not (folder / 'unauthorized.safe.json').exists()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parameterization = study.parameterization_runner(PARAMETERIZATION)
    reference = parameterization.parent_runner(REFERENCE)
    test_derivatives_and_solutions()
    test_paired_resampling()
    test_layouts_and_stock(parameterization, reference)
    test_source_phase(parameterization, reference)
    print('Invented convex derivatives, independent certificates, phase seals, ties and bootstrap passed')
