"""Rederive the generated projected recurrence in normalized residual coordinates."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import exp, isclose, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'regularized'
AGGREGATE = HERE.parents[2] / 'results/general_benchmarks_evidence_loss/ld-generated-projected-regularized-path.json'


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def replay(penalty, sign, end, ages, archived):
    residual, nuisance = 1.0, 0.0
    scale = sqrt(penalty) if penalty else 1.0
    qroot = sqrt(penalty)
    eta = 4.0 / 5.0
    past_energy = 1.0
    past_even = 1.0
    past_invariant = 1.0
    maxs = defaultdict(float)
    checked = 0
    for t in range(end + 1):
        magnitude_x2 = 5 / (16 * (t + 1))
        a = sqrt(magnitude_x2)
        b = sqrt(1 - magnitude_x2)
        if sign == 'alternating' and t % 2:
            b = -b
        c = qroot * b
        y = nuisance / scale
        energy = residual ** 2 + (nuisance ** 2 if penalty else 0)
        assert energy <= past_energy + 1e-14
        past_energy = energy
        invariant = residual + a / b * y
        if sign == 'alternating' and penalty and t % 2 == 0 and t > 0:
            factor = 1 - 11 * penalty / (128 * (t - 1))
            assert energy <= factor * past_even + 1e-14
        if t % 2 == 0:
            past_even = energy
        if sign == 'monotone':
            assert residual >= 0 and y >= 0
            assert invariant <= past_invariant + 1e-14
            past_invariant = invariant
        if not penalty:
            assert residual >= exp(-1 / 3) * (t + 1) ** (-1 / 3) - 1e-14
        if t in ages:
            reference = archived[t]
            found = {'residual': abs(residual), 'nuisance_value': y,
                     'objective': energy / 2, 'local_invariant': invariant}
            for key, value in found.items():
                maxs[key] = max(maxs[key], abs(value - reference[key]))
                assert isclose(value, reference[key], abs_tol=2e-10, rel_tol=0)
            checked += len(found)
        if penalty:
            # Matrix entries of I - eta q q^T for q=(a,-sqrt(lambda)*b).
            diag_e = 1 - eta * a * a
            diag_y = 1 - eta * c * c
            cross = eta * a * c
            residual, nuisance = diag_e * residual + cross * nuisance, cross * residual + diag_y * nuisance
        else:
            nuisance += eta * a * b * residual
            residual *= 1 - 1 / (4 * (t + 1))
    return checked, dict(maxs)


def main(output):
    lock = read(SOURCE / 'lock.json')
    assert lock['protocol_sha256'] == pin(SOURCE / 'protocol.json')
    assert lock['code_sha256'] == pin(SOURCE / 'run.py')
    p = read(SOURCE / 'protocol.json')
    a = read(AGGREGATE)
    assert a['lock_sha256'] == pin(SOURCE / 'lock.json')
    assert a['matched_effective_strengths'] == p['steps']
    counts = 0
    errors = defaultdict(float)
    for penalty, mode in product(('0', '0.05', '0.2', '0.4', '0.6'), ('alternating', 'monotone')):
        profile = a['rows'][penalty][mode]
        assert profile['max_step_old_error'] < 2e-15
        records = profile['path']
        assert [item['age'] for item in records] == p['ages']
        tally, maxs = replay(float(penalty), mode, p['steps'], set(p['ages']), {row['age']: row for row in records})
        counts += tally
        for key, delta in maxs.items():
            errors[key] = max(errors[key], delta)
    h = a['rows']['0.6']
    e_alternating = h['alternating']['path'][-1]['residual']
    e_monotone = h['monotone']['path'][-1]['residual']
    floor = 1 - sqrt(25 / 33)
    assert isclose(floor, h['monotone']['monotone_floor'], abs_tol=1e-14, rel_tol=0)
    assert e_alternating < e_monotone / 2 and e_monotone > floor
    assert e_alternating < h['alternating']['path'][-2]['residual']
    zero_a = a['rows']['0']['alternating']['path']
    zero_m = a['rows']['0']['monotone']['path']
    assert [r['residual'] for r in zero_a] == [r['residual'] for r in zero_m]
    receipt = {'plan': lock['protocol_sha256'], 'source': lock['code_sha256'],
               'aggregate': pin(AGGREGATE), 'independent_audit_source': pin(Path(__file__)),
               'checked_scalar_samples': counts, 'max_abs_discrepancy_by_measure': dict(errors),
               'within_cell_full_trajectory_energy_sign_checks': 10 * (p['steps'] + 1),
               'two_step_energy_inequality_checks': 4 * p['steps'] // 2,
               'primary_positive_sign_numerical_floor': floor,
               'late_monotone_to_alternating_residual_ratio_at_lambda_0_6': e_monotone / e_alternating,
               'scope': 'generated rank-one projection, fixed target, exact statements in real arithmetic'}
    with output.open('x', encoding='utf-8') as file:
        json.dump(receipt, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps(receipt, sort_keys=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
