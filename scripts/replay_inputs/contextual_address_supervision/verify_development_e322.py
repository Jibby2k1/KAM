"""Independently check the E322 promotion from the aggregate-only 60-cell seal."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean


ARMS = ('wide-affine', 'wide-qk-silu', 'bank-affine', 'bank-qk-silu')
SEEDS = (322031, 322047, 322059, 322063, 322087)
OBJECTIVES = ('answer-only', 'true-address', 'sham-address')
PLAN = '22783f9ec5108177a485a44a60dabad5e8053da3dd72f6b459c3c5547c41899f'
CANARY = '5b5f5b999a589cc90f614db67945b5b3cc8f1ed5044bbbfe912235fff5086537'
RULE = {'first_accuracy': .85, 'strict_equality_accuracy': .55,
        'strict_gain_over_answer': .15, 'paired_seeds': 4}
METRICS = ('equality_accuracy', 'equality_strict', 'equality_nll', 'first_accuracy', 'first_strict', 'first_nll')
ROUTING = ('top1', 'top4', 'target_mass', 'nll', 'mean_rank')
HEX = re.compile(r'[a-f0-9]{64}\Z')


def need(test, code):
    if not test:
        raise ValueError(code)


def cell(seed, arm, objective):
    return f'{seed}:{arm}:{objective}'


def verify(payload):
    need(payload['study'] == 'kam-e322-second-block-operand-localization-v1' and
         payload['plan_sha256'] == PLAN and payload['canary_sha256'] == CANARY and
         payload['held_wires_constructed'] is False and payload['matched_cells'] == 60,
         'fixed development provenance differs')
    exposure = payload['objective_label_exposure_per_cell']
    need(exposure == {'answer_scalar_labels': 131072, 'nominal_active_auxiliary_labels': 196608,
                      'answer_only_nonzero_weight_auxiliary_labels': 0,
                      'true_and_sham_nonzero_weight_auxiliary_labels_each': 196608}, 'objective exposure differs')
    all_cells = {cell(*entry) for entry in product(SEEDS, ARMS, OBJECTIVES)}
    pins = payload['terminal_receipts_sha256']
    trajectories = payload['checkpoint_trajectories']
    optional = payload['final_optional_development']
    need(set(pins) == set(trajectories) == set(optional) == all_cells and len(set(pins.values())) == 60 and
         all(type(pin) is str and HEX.fullmatch(pin) for pin in pins.values()), '60-cell roster differs')
    for fits in trajectories.values():
        need(fits[0]['age'] == 0 and fits[-1]['age'] == 2048 and all(a['age'] < b['age'] and
                a['train_elapsed_seconds'] < b['train_elapsed_seconds'] for a, b in zip(fits, fits[1:])),
             'archived maturity or wall clock differs')
        for point in fits:
            need(set(point['development']) == {'48', '80'} and
                 isinstance(point['checkpoint_sha256'], str) and HEX.fullmatch(point['checkpoint_sha256']) and
                 isfinite(point['train_elapsed_seconds']), 'archived checkpoint scope differs')
    for seed in SEEDS:
        initial = [{w: q['answer'] for w, q in trajectories[cell(seed, a, o)][0]['development'].items()}
                   for a, o in product(ARMS, OBJECTIVES)]
        need(all(row == initial[0] for row in initial), 'shared initial answer readback differs')

    compact = {}
    for width in ('48', '80'):
        compact[width] = {}
        for arm in ARMS:
            compact[width][arm] = {}
            for objective in OBJECTIVES:
                values = [trajectories[cell(seed, arm, objective)][-1]['development'][width] for seed in SEEDS]
                header = payload['final_equal_seed_development_summary'][width][arm][objective]
                answer = {name: mean(row['answer'][name] for row in values) for name in METRICS}
                for key, value in answer.items():
                    need(isfinite(value) and value >= 0 and ('nll' in key or value <= 1) and
                         isclose(value, header['native_answer_five_seed_equal_mean'][key], rel_tol=1e-13),
                         'five-seed answer mean differs')
                routes = {}
                for layer, task in product(('0','1'), ('equality','first_alias')):
                    heads = [head for row in values for head in row['true_address_reference'][layer][task]]
                    need(len(heads) == len(SEEDS) * (2 if task == 'equality' else 1), 'registered head count changed')
                    values_on_head = {m: mean(h[m] for h in heads) for m in ROUTING}
                    for key, value in values_on_head.items():
                        need(isfinite(value) and value >= 0 and isclose(value,
                             header['true_address_reference_means'][f'{layer}/{task}'][key], rel_tol=1e-13),
                             'five-seed routing mean differs')
                    routes[f'{layer}/{task}'] = values_on_head
                compact[width][arm][objective] = {'answer': answer, 'routes': routes}

    released = payload['release']
    need(released['fixed_age'] == 2048 and released['admission_width'] == 48 and released['rule'] == RULE,
         'release gate was changed')
    passes = []
    arm_passes = {arm: 0 for arm in ARMS}
    seed_table = {}
    for seed in SEEDS:
        by_arm = {}
        for arm in ARMS:
            answer, true, sham = [trajectories[cell(seed, arm, name)][-1]['development']['48']['answer']
                                  for name in OBJECTIVES]
            gain = true['equality_strict'] - answer['equality_strict']
            band = (true['first_accuracy'], true['equality_strict'], gain)
            pass_arm = all(value >= limit for value, limit in zip(band, (.85, .55, .15)))
            row = {'true_first_bit_accuracy': band[0], 'true_strict_equality': band[1],
                   'answer_only_strict_equality': answer['equality_strict'],
                   'matched_sham_strict_equality': sham['equality_strict'],
                   'true_minus_answer_strict_equality': gain, 'pass': pass_arm}
            need(released['seed_accounts'][str(seed)]['arms'][arm] == row, 'seed-specific promotion does not replay')
            arm_passes[arm] += int(pass_arm)
            by_arm[arm] = row
        pass_seed = all(value['pass'] for value in by_arm.values())
        need(released['seed_accounts'][str(seed)]['all_four_architecture_geometry_lanes_pass'] is pass_seed,
             'joint seed promotion changed')
        if pass_seed:
            passes.append(seed)
        seed_table[str(seed)] = by_arm
    result = len(passes) >= 4
    need(released['same_five_seed_group_passes'] == len(passes) and released['held_release'] is result,
         'held promotion decision does not replay')
    return {'validated_matched_fits': 60, 'held_release': result, 'joint_passing_seeds': passes,
            'passing_count_by_arm': arm_passes, 'standalone_width48_seed_gates': seed_table,
            'five_seed_development_means': compact}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('aggregate', type=Path)
    p.add_argument('sha256')
    args = p.parse_args()
    raw = args.aggregate.read_bytes()
    need(sha256(raw).hexdigest() == args.sha256, 'exact aggregate checksum differs')
    print(json.dumps(verify(json.loads(raw)), sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
