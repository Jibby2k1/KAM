"""Generated-fixture-only checks of matrix, score, radius and custody."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import effective_matcher as analysis

RUNNER_PATH = Path('/private/tmp/kam-dec01-public.qux912/scripts/replay_inputs/clause_length_transfer/run_generated.py')


def test_basis_and_radius():
    dtype = torch.float64
    source = torch.Generator().manual_seed(916)
    left = torch.randn(30, 4, generator=source, dtype=dtype)
    right = torch.randn(30, 4, generator=source, dtype=dtype)
    out = torch.randn(30, generator=source, dtype=dtype)
    directions = torch.randn(2, 4, generator=source, dtype=dtype)
    interaction = torch.randn(4, 4, generator=source, dtype=dtype)
    rotations = torch.linalg.qr(torch.randn(2, 4, 4, generator=source, dtype=dtype)).Q
    u, v = rotations
    matrix = analysis.effective_matrix(left, right, out)
    rotated = analysis.effective_matrix(left @ u.T, right @ v.T, out)
    rotated_interaction = u @ interaction @ v.T
    torch.testing.assert_close(rotated, u @ matrix @ v.T)
    torch.testing.assert_close((matrix * interaction).sum(), (rotated * rotated_interaction).sum())
    teacher, original_parts = analysis.project(matrix, directions)
    rotated_directions = torch.stack((u @ directions[0], v @ directions[1]))
    rotated_teacher, rotated_parts = analysis.project(rotated, rotated_directions)
    torch.testing.assert_close(rotated_teacher, u @ teacher @ v.T)
    torch.testing.assert_close(rotated_parts, u @ original_parts @ v.T)
    torch.testing.assert_close(matrix, original_parts.sum(dim=0))
    gram = original_parts.flatten(1) @ original_parts.flatten(1).T
    torch.testing.assert_close(gram, gram.diagonal().diag(), rtol=0, atol=1e-11)
    rescale = torch.linspace(.3, 2., 30, dtype=dtype)[:, None]
    permutation = torch.randperm(30, generator=source)
    scaled = analysis.effective_matrix((left * rescale)[permutation], (right / rescale)[permutation], out[permutation])
    torch.testing.assert_close(matrix, scaled)
    basis = torch.eye(4, dtype=dtype)
    rank_probe = analysis.dictionary_summary(basis.repeat_interleave(4, dim=0), basis.repeat(4, 1))
    assert rank_probe['numerical_rank'] == 16 and rank_probe['condition_if_full_row_rank'] == 1.

    stock, target = .65, -1.
    margin = .77
    # Shift M to get the desired signed starting margin without choosing D's orientation.
    matrix = matrix + (target * margin - stock - (matrix * interaction).sum()) * interaction / interaction.square().sum()
    margins = torch.tensor([margin, -2.4, 0., 1.2], dtype=dtype)
    tensors = torch.stack((interaction, interaction, torch.zeros_like(interaction), torch.zeros_like(interaction)))
    radii, incorrect, infinite = analysis.perturbation_radius(margins, tensors)
    closest = -target * margin * interaction / interaction.square().sum()
    torch.testing.assert_close(radii, closest.norm().reshape(1))
    torch.testing.assert_close(target * (stock + ((matrix + closest) * interaction).sum()), torch.tensor(0., dtype=dtype), atol=2e-14, rtol=0)
    assert target * (stock + ((matrix + .999 * closest) * interaction).sum()) > 0
    assert target * (stock + ((matrix + 1.001 * closest) * interaction).sum()) < 0
    assert (incorrect, infinite) == (2, 1)


def test_same_margin(runner):
    latent = runner.directions()
    panel = runner.make_panel(541, 'invented-fixture:geometry', (3, 4, 6), 14, latent, train=False)
    model = runner.new_model('covariance', 541)
    with torch.no_grad():
        model.out.copy_(torch.linspace(-.12, .28, runner.RANK))
    matrix, parts, _ = analysis.frozen_geometry(model, latent)
    first = analysis.interactions(panel.values, panel.valid)
    second = analysis.interactions(panel.relabeled_values(), panel.valid)
    torch.testing.assert_close(first, second, rtol=0, atol=2e-14)
    reconstructed = panel.target.double() * (panel.stock.double() + (first * matrix).sum(dim=(-2, -1)))
    direct = runner.margins(model, panel, panel.values).double()
    torch.testing.assert_close(reconstructed, direct, rtol=0, atol=2e-6)
    current = analysis.empirical(runner, model, matrix, parts, matrix, panel, (first, second))
    pooled = current['pooled']
    assert pooled['initial_factors_same_readout_strict_correct_same_stock'] == pooled['fp64_reconstructed_strict_correct']
    assert pooled['strict_decision_agreement'] == 42 and pooled['layout_decision_agreement'] == 84
    assert sum(current[str(n)]['families'] for n in (3, 4, 6)) == pooled['families']
    invalid = panel.values.clone()
    invalid[0, 1, 0, -1] += .01
    try:
        analysis.interactions(invalid, panel.valid)
    except ValueError as error:
        assert 'Candidate B bags differ' in str(error)
    else:
        raise AssertionError('Mismatched marginals were admitted')


def test_two_seals(runner):
    with patch.multiple(runner, SEEDS=(101, 109), AGES=(8, 16, 24, 32), BATCH=8, TRAIN_FAMILIES=32,
                        HELD_PER_LENGTH=14, LATENT_SEED=100), TemporaryDirectory() as temp:
        primary, replay = Path(temp) / 'primary', Path(temp) / 'replay'
        pin = runner.fit(primary)
        assert runner.fit(replay) == pin
        result = analysis.run_analysis(runner, primary, replay, pin)
        zero = result['101']['ages']['0']['matrix_geometry']
        assert zero['signed_teacher_cosine'] is None and zero['effective_frobenius_norm'] == 0.
        assert len(result['109']['ages']) == 5
        assert result['109']['ages']['32']['empirical']['unseen']['16']['families'] == 14
        tape = replay / runner.checkpoint_name(109, 'self_attention', 32)
        with tape.open('ab') as target:
            target.write(b'tamper')
        with patch.object(runner, 'make_panel', side_effect=AssertionError('Opened diagnostic panel before two seals')):
            try:
                analysis.run_analysis(runner, primary, replay, pin)
            except ValueError as error:
                assert 'Pinned bytes differ' in str(error)
            else:
                raise AssertionError('Damaged independent replay was admitted')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = analysis.import_runner(RUNNER_PATH, analysis.RUNNER_SHA256)
    test_basis_and_radius()
    test_same_margin(runner)
    test_two_seals(runner)
    print('Generated effective matcher geometry, FP32 parity, and two-lock custody passed')
