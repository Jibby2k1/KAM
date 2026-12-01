"""Verify the public E169 aggregate and custody receipts using the standard library."""
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
import json

PACKAGE = Path(__file__).resolve().parent


def load(name):
    return json.loads((PACKAGE / name).read_bytes())


def digest(name):
    return sha256((PACKAGE / name).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    lines = (PACKAGE / 'SHA256SUMS').read_text().splitlines()
    files = ('PROTOCOL.md', 'README.md', 'design.json', 'receipts/design-lock.json',
             'receipts/independent-rank-readback.json', 'receipts/qualification-summary.json',
             'replay.py', 'run_e169.py', 'verify_public.py')
    require(lines == [f'{digest(name)}  {name}' for name in files], 'package checksum mismatch')
    design = load('design.json')
    lock = load('receipts/design-lock.json')
    qualification = load('receipts/qualification-summary.json')
    svd = load('receipts/independent-rank-readback.json')
    require(lock['before_dev_and_held_generation'] and lock['absolute_route_and_retention_rules_registered'],
            'preregistration receipt invalid')
    for name in ('PROTOCOL.md', 'design.json', 'run_e169.py'):
        require(digest(name) == lock['code_sha256'][name] == qualification['commitments']['own'][name],
                'original study source changed')
    require(qualification['commitments']['previous'] == design['preserved_inputs_sha256'],
            'source commitment discrepancy')
    require(svd['qualification_sha256'] == qualification['original_private_qualification_sha256']
            == '0a8fe9cfcd47aa6a74735037bd21d7ed03fc65f5a05de1ec3e954e9459101f2c',
            'independent readback links to a different private qualification')
    require(svd['development_episodes'] == qualification['dev_role_counts']['episodes'] == design['dev']['episodes'] == 64,
            'development episode count changed')
    require(qualification['status'] == 'source_rank_and_floor_gate_failed' and not qualification['held_generated']
            and qualification['private_map_sha256'] is None and qualification['dev_covariance_fidelity'] == {}
            and 'dev_episode_ids_private' not in qualification and not svd['held_generated'],
            'stop or private scope changed')
    fixture = qualification['numerics_fixture']
    require(fixture['predict_before_reveal_exact'] and all(
        isfinite(value) and 0 <= value <= design['feature_and_covariance_tolerance']
        for key, value in fixture.items() if key.endswith('_max_abs')), 'numeric fixture changed')
    causal = qualification['frozen_causality']
    require(causal['unseen_suffix_and_padding_bitwise'] and
            0 <= causal['short_prefix_max_abs'] <= design['short_prefix_tolerance'], 'causality fixture changed')
    expected = {'658621': {'route': (11, 26), 'dense': (32, 23)},
                '658639': {'route': (10, 29), 'dense': (32, 21)},
                '658663': {'route': (30, 24), 'dense': (32, 18)}}
    require(set(qualification['development_qualifications']) == set(svd['readback']) == set(expected),
            'checkpoint coverage changed')
    failures = []
    for seed, branches in expected.items():
        measured = qualification['development_qualifications'][seed]['branches']
        require(set(measured) == set(svd['readback'][seed]) == set(branches), 'branch coverage changed')
        for branch, counts in branches.items():
            summary = measured[branch]
            values = summary['raw_second_moment_eigenvalues']
            require(len(values) == 32 and all(isfinite(x) for x in values) and values == sorted(values)
                    and values[-1] > 0 and values[0] >= -1e-12 * values[-1], 'invalid 32D spectrum')
            floor = design['ridge_trace_fraction'] * sum(values) / len(values)
            cutoff = design['eigenvalue_relative_cutoff'] * values[-1]
            rank = sum(x > cutoff for x in values)
            occupancy = sum(x <= floor for x in values)
            require(isclose(floor, summary['floor'], rel_tol=1e-13)
                    and isclose(cutoff, summary['relative_cutoff'], rel_tol=1e-13), 'threshold differs')
            independent = svd['readback'][seed][branch]
            require((rank, occupancy) == counts == (summary['raw_rank'], summary['eigenvalues_at_or_below_ridge_mass'])
                    == (independent['raw_rank'], independent['eigenvalues_at_or_below_ridge_mass'])
                    and 0 <= independent['relative_max_spectrum_delta'] <= 1.05e-14, 'rank or readback differs')
            gate = {'raw_second_moment_rank_32': rank == 32,
                    'ridge_floor_count_admitted': occupancy <= design['max_eigenvalues_at_or_below_floor'],
                    'map_condition_admitted': 1 <= summary['map_condition'] <= design['max_map_condition_number']}
            require(gate == summary['gate'] and not all(gate.values()), 'gate fields disagree')
            failures.append({'seed': seed, 'branch': branch, 'misses': [key for key, passed in gate.items() if not passed]})
    require(failures == qualification['failed_dev_branches'], 'source stop reasons differ')
    print('E169 checksums and all six development stops verified. Held generation stayed closed.')


if __name__ == '__main__':
    main()
