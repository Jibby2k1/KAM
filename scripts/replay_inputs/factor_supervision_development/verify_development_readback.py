"""Recompute the E320 promotion gate from sealed, aggregate-only fit summaries."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


SEEDS = (320031, 320047, 320059, 320063, 320087)
ARCHITECTURES = ('T1-adaptive', 'K4-adaptive')
OBJECTIVES = ('scalar', 'teacher', 'crossed')
CHECKPOINT_AGES = (0, 256, 768, 1536)
PHYSICAL_CANARY = '45f472bf876c923c15ebb38943cdff550ba5b2acff34cf3a0924b65c9c0ca30c'
FIT_LOCK = '678eeebdefd4d1bea66a3aefad3c25855c66ef2c80bfb1f417abb2fd10f13038'


def verify(report):
    assert report['all_30_complete'] and report['final_age'] == 1536
    assert report['canary_sha256'] == PHYSICAL_CANARY and report['lock_sha256'] == FIT_LOCK
    assert not report['E290_original_held_generated_or_read'] and not report['E320_held_generated']
    normalizer = report['same_reference_normalizer']['value']
    assert isfinite(normalizer) and normalizer > 0
    fixed_keys = [(s, a, o) for s in SEEDS for a in ARCHITECTURES for o in OBJECTIVES]
    pins = report['immutable_terminal_pins']
    assert set(pins) == {str(i) for i in range(30)} and len(set(pins.values())) == 30
    fits = report['by_fit']
    assert set(fits) == {f'{s}/{a}/{o}' for s, a, o in fixed_keys}
    output = {}
    bank_initial = {}
    fit_tapes = {}
    for i, (seed, arch, obj) in enumerate(fixed_keys):
        row = fits[f'{seed}/{arch}/{obj}']
        binding = row['binding']
        assert (binding['cell'], binding['seed'], binding['architecture'], binding['objective']) == (i, seed, arch, obj)
        assert binding['canary_sha256'] == PHYSICAL_CANARY and binding['lock_sha256'] == FIT_LOCK
        assert row['status'] == 'completed_matched_fit'
        assert row['runtime']['gpu'] == 'NVIDIA L4' and row['runtime']['precision'] == 'deterministic FP32 TF32 off'
        assert not row['E290_original_held_generated_or_read'] and not row['E320_held_generated']
        assert row['scalar_response_exposure'] == 442368 and row['optimizer_updates'] == 1536
        assert 0 < row['elapsed_seconds'] <= 480 and 0 < max(row['peak_cuda'].values()) <= 4 * 1024**3
        params = row['parameter_count']
        assert isinstance(params, int) and params > 0
        fit_tapes.setdefault(seed, set()).add(binding['fit']['x_sha256'])
        bank_initial.setdefault((seed, arch), set()).add(binding['initial_weights_sha256'])
        assert set(row['stages']) == {str(a) for a in CHECKPOINT_AGES}
        assert row['stages']['0']['model_tensor_sha256'] == binding['initial_weights_sha256']
        ages = {}
        for previous, age in zip(CHECKPOINT_AGES, CHECKPOINT_AGES[1:]):
            assert row['stages'][str(age)]['fit_interval']['updates'] == age - previous
        for age in CHECKPOINT_AGES:
            stage = row['stages'][str(age)]
            data = stage['development']
            representation = data['representation']
            assert representation['observations'] == 384 * 24
            r2 = representation['teacher_representation_r2']
            assert isclose(r2, 1 - sum(representation['teacher_coordinate_mean_square_error']) /
                           representation['zero_feature_reference_energy'], abs_tol=1e-12)
            late = {label: data['scores'][label]['late']['nmse'] for label in ('adapted', 'own_prior_only')}
            for label in late:
                metrics = data['scores'][label]['late']
                assert late[label] == metrics['mse'] / normalizer and metrics['episodes'] == 384
            ages[str(age)] = {'teacher_r2': r2, 'late_nmse': late['adapted'], 'own_prior_late_nmse': late['own_prior_only']}
        output[(seed, arch, obj)] = ages
    assert all(len(x) == 1 for x in fit_tapes.values()) and all(len(x) == 1 for x in bank_initial.values())
    assert len({next(iter(x)) for x in fit_tapes.values()}) == 5

    final = '1536'
    passes_both = []
    per_arch = {arch: [] for arch in ARCHITECTURES}
    for seed in SEEDS:
        pass_flags = []
        for arch in ARCHITECTURES:
            values = {obj: output[(seed, arch, obj)][final] for obj in OBJECTIVES}
            teacher = values['teacher']
            r2 = teacher['teacher_r2']
            gain_prior = teacher['own_prior_late_nmse'] - teacher['late_nmse']
            gain_scalar = values['scalar']['late_nmse'] - teacher['late_nmse']
            gain_crossed = values['crossed']['late_nmse'] - teacher['late_nmse']
            passed = r2 >= .25 and gain_prior >= .05 and gain_scalar >= .05
            actual = report['decision']['by_seed'][str(seed)]['architectures'][arch]
            assert actual == {'teacher_r2': r2, 'own_prior_minus_adapted_late_nmse': gain_prior,
                              'paired_scalar_minus_teacher_late_nmse': gain_scalar, 'passes': passed}
            per_arch[arch].append({'seed': seed, 'teacher_r2': r2, 'gain_vs_prior': gain_prior,
                                  'gain_vs_scalar': gain_scalar, 'gain_vs_crossed': gain_crossed, 'passes': passed})
            pass_flags.append(passed)
        joint = all(pass_flags)
        assert report['decision']['by_seed'][str(seed)]['joint_same_seed_passes'] == joint
        if joint:
            passes_both.append(seed)
    assert report['decision']['paired_seeds_passing_both'] == len(passes_both)
    assert report['decision']['release'] == (len(passes_both) >= 4)
    return {'verified_fit_cells': len(fits), 'verified_dev_episodes_per_cell': 384, 'passed_joint_paired_seeds': passes_both,
            'held_release_authorized': len(passes_both) >= 4, 'old_held_data_opened': False,
            'development_by_architecture': {arch: {'fit_seeds': rows,
                'paired_seed_means': {k: mean(row[k] for row in rows) for k in
                                      ('teacher_r2', 'gain_vs_prior', 'gain_vs_scalar', 'gain_vs_crossed')},
                'scope': 'descriptive development only'} for arch, rows in per_arch.items()}}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('aggregate', type=Path)
    cli.add_argument('sha256')
    args = cli.parse_args()
    raw = args.aggregate.read_bytes()
    assert sha256(raw).hexdigest() == args.sha256
    print(json.dumps(verify(json.loads(raw)), sort_keys=True, indent=2))
