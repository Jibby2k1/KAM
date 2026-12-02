"""Independently derive E260 single-checkpoint diagnostics using public prior counts only."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from orientation_law import describe_law, fixed_law, independent_law, need
from audit_e260 import HERE, LOCK_SHA, checked_blob, hash_assignment, raw_json


def as_int(events, key):
    return events[key]['count']


def preview(e209, e255, lock, hash_salt):
    n = lock['held_rows']
    balance = lock['exactly_balanced_mirror_rows']
    hashed_mirrors = sum(hash_assignment(n, hash_salt))
    band = Fraction(lock['primary_margin_numerator'], lock['primary_margin_denominator'])
    result = {}
    for arm in lock['checkpoint_order']:
        case = e209['checkpoint_summary'][arm]['events']
        branches = {}
        for name in ('corrected','raw'):
            left = as_int(case, name + '_forward')
            right = as_int(case, name + '_mirror')
            both = as_int(case, name + '_strict_both')
            pooled = as_int(case,'raw_pooled')
            before = as_int(case,name + '_assigned_one_pass')
            variant = 'hashed_one_view_corrected' if name == 'corrected' else 'hashed_one_view_raw_as_timed'
            original = e255['by_checkpoint'][arm][variant]
            after = original['one_view_correct']
            need(pooled == original['mirror_correct'], 'archived pooling counts differ')
            stats = {'both_correct': both, 'forward_only_correct': left-both,
                     'mirror_only_correct': right-both, 'neither_correct': n-left-right+both}
            need(all(x >= 0 for x in stats.values()), 'published marginal correctness arithmetic failed')
            variants = {'independent_fair': independent_law(stats), 'uniform_exact_balance': fixed_law(stats,balance),
                        'uniform_conditional_on_e248_mirror_count': fixed_law(stats,hashed_mirrors)}
            measures = {label: describe_law(law,denom,n,pooled,{'e209_exact_balance': before,'e248_opaque_hash': after},band)
                        for label,(law,denom) in variants.items()}
            expected = Fraction(left + right, 2)
            conditional = Fraction(left) + Fraction(hashed_mirrors,n) * (right-left)
            branches[name] = {'cases': n, 'potential_correctness': stats, 'pooled_correct': pooled,
                             'always_forward_correct': left, 'always_mirror_correct':right,
                             'fair_expected_correct': float(expected),'fair_expected_minus_pool_accuracy': float((expected-pooled)/n),
                             'assignments': {label: {'mirror_count': quota,'correct':hits,'accuracy_minus_pooled':float(Fraction(hits-pooled,n)),
                                                      'accuracy_minus_fair_expected': float((hits-expected)/n)}
                                             for label,quota,hits in [('e209_exact_balance',balance,before),('e248_opaque_hash',hashed_mirrors,after)]},
                             'e248_global_quota_minus_fair_expected_accuracy':float((conditional-expected)/n),
                             'e248_realized_minus_matching_quota_expected_accuracy':float((after-conditional)/n),
                             'exact_orientation_laws': measures}
        result[arm] = branches
    return result


def compare_clusters(actual, reference, lock):
    need(actual['status'] == 'complete-aggregate-only' and actual['study'] == lock['study'] and
         actual['checkpoint_order'] == lock['checkpoint_order'] and actual['analysis_lock_sha256'] == LOCK_SHA and
         actual['held_rows'] == lock['held_rows'] and actual['fixed_held_outcomes_conditional_randomization'] is True and
         actual['e209_exact_original_aggregate_replayed'] is True and actual['e248_hashed_policy_and_timing_fidelity_replayed'] is True and
         actual['e255_original_checkpoint_bootstrap_and_grade_replayed'] is True and actual['no_per_case_or_source_outputs_written'] is True,
         'custody or finite-roster output did not qualify')
    for arm, branches in reference.items():
        for name, row in branches.items():
            obtained = actual['by_checkpoint'][arm][name]
            need(all(obtained[k] == v for k,v in row.items()), 'single-model exact distribution differs from independent safe reconstruction')
    for name in ('corrected','raw'):
        shared = actual['equal_fixed_three_arm_shared_orientation'][name]
        v = [value[name] for value in reference.values()]
        total = len(v) * lock['held_rows']
        need(shared['equal_fixed_arm_count'] == len(v) and isclose(shared['pool_accuracy'],sum(w['pooled_correct'] for w in v)/total) and
             isclose(shared['fair_expected_accuracy'],sum(w['fair_expected_correct'] for w in v)/total),
             'shared scalar expectation differs from safe constituent means')
        for fn in ('e209_exact_balance','e248_opaque_hash'):
            need(isclose(shared['realized_assignments'][fn]['accuracy_equal_arm'],sum(w['assignments'][fn]['correct'] for w in v)/total),
                 'shared scalar fixed-assignment count differs')
        limit = (sum(w['exact_orientation_laws']['independent_fair']['sd_accuracy'] for w in v) / len(v)) ** 2
        need(0 <= shared['independent_fair_shared_assignment_variance_accuracy'] <= limit + 1e-14,
             'joint shared orientation variance impossible from marginal bounds')


def main():
    p = ArgumentParser(description=__doc__)
    for field in ('e209','e255','e248-lock'):
        p.add_argument('--' + field, type=Path, required=True)
    p.add_argument('--e260', type=Path)
    args = p.parse_args()
    lock = json.loads(checked_blob(HERE / 'SOURCE_LOCK_E260.json',LOCK_SHA))
    e209 = json.loads(checked_blob(args.e209,lock['e209_aggregate_sha256']))
    e255 = json.loads(checked_blob(args.e255,lock['e255_aggregate_sha256']))
    legacy = json.loads(checked_blob(args.e248_lock,'a62e4867049330b23cb9d37f9d4ebc6f23648c91021a8745247cfe4aaef0219e'))
    projected = preview(e209,e255,lock,legacy['one_view_salt'])
    if args.e260:
        compare_clusters(json.loads(args.e260.read_bytes()),projected,lock)
        response = {'status':'verified_safe_aggregate','aggregate_sha256':sha256(args.e260.read_bytes()).hexdigest(),
                    'exact_independent_single_arm_distributions':6, 'shared_cross_arm_moments_partially_verified':True,
                    'native_role_fields_or_vectors_opened':0}
    else:
        response = {'status':'arithmetic_projection_from_public_aggregate','by_checkpoint': projected,
                    'independent_native_authentication_or_joint_variance_run':False}
    print(raw_json(response).decode(),end='')


if __name__=='__main__':
    main()
