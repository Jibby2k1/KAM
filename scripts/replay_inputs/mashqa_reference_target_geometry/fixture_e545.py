"""Independent positive, distribution-shift, role-custody and native-shape checks."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import owner_e545 as owner
import selector_e545 as work


def stopped(fn, code):
    try:
        fn()
    except ValueError as error:
        assert str(error) == 'e545-' + code
    else:
        raise AssertionError(code)


def controlled(geo):
    cases = [('anchor', True), *((f'generated-{i:02d}', False) for i in range(20))]
    ordered = sorted([c for c, old in cases if not old], key=lambda c: geo.stable('reserve', c))
    expected = geo.commitment(ordered[:4])
    lock = work.freeze_roles(cases, geo, expected, counts=(1, 20, 4, 4, 12))
    stopped(lambda: work.freeze_roles(cases, geo, 'f' * 64, counts=(1, 20, 4, 4, 12)),
            'unchanged-original-128-audit-reserve')
    assert tuple(ordered[:4]) == lock.audit
    assert tuple(sorted(ordered[4:], key=work.reference_hash)[:4]) == lock.reference
    first, second, *other = sorted(lock.candidates, key=lambda c: geo.stable('selection', c))
    target, *off = other
    eye = np.eye(4)
    key_axes = {lock.anchor[0]: 0, first: 0, second: 0, target: 1, **{c: 2 for c in off},
                **{c: 1 for c in lock.reference + lock.audit}}
    rows = {component: geo.Case(component, old, (2, 2), 1, 12, eye[0], eye[key_axes[component]])
            for component, old in cases}
    before = [rows[c] for c in lock.anchor + lock.reference + lock.candidates]
    audit = [rows[c] for c in lock.audit]
    stopped(lambda: work.select(geo, lock, before + audit, slots=2),
            'only-fixed-anchor-reference-and-candidate-inputs-before-selection')
    stopped(lambda: work.select(geo, lock, before[::-1], slots=2),
            'only-fixed-anchor-reference-and-candidate-inputs-before-selection')
    not_enough, stop = work.select(geo, lock, before, slots=12)
    assert not_enough is None and stop['matched_quota_capacity'] == 11
    selected, selection_receipt = work.select(geo, lock, before, slots=2)
    result = work.evaluate(geo, lock, before, audit, selected, selection_receipt)
    names = {arm: tuple(before[i].component for i in chosen) for arm, chosen in selected[0].items()}
    assert names['hash'] == (first, second) and names['reference_target'][0] == target
    assert result['decision'] == 'matched_fit_reserve_manipulation_met'
    # Solve directly in the primal's known diagonal basis with exact rational arithmetic.
    ridge = Fraction(1, 1024)
    reference_for = lambda active: ridge / (ridge + sum(key_axes[c] == 1 for c in active))
    for arm, roster in names.items():
        mean = reference_for(lock.anchor + roster)
        measured = result['arm_details'][arm]['reference_projected_lift_residual']['mean']
        assert abs(measured - float(mean)) < 1e-14
    assert abs(result['target_minus_hash_audit_residual_reduction'] - float(Fraction(1024, 1025))) < 1e-14
    assert result['coupling_secondary_only']['mean_projected_lift_distance'] == 0
    shifted = [replace(row, key_delta=eye[3]) for row in audit]
    miss = work.evaluate(geo, lock, before, shifted, selected, selection_receipt)
    assert miss['decision'] == 'matched_fit_reserve_manipulation_missed'
    assert miss['target_minus_hash_audit_residual_reduction'] == 0
    assert miss['target_minus_hash_reference_residual_reduction'] > .99
    assert miss['coupling_secondary_only']['matched_points'] == len(audit)
    assert miss['coupling_secondary_only']['anchor_to_arm_mean_gain_difference_bound'] == 1
    return {"distinct_controlled_test_cases": len(cases), "same_reference_audit_effect": round(result['target_minus_hash_audit_residual_reduction'], 12),
            "changed_audit_only_effect": miss['target_minus_hash_audit_residual_reduction'],
            "changed_audit_does_not_refit_or_change_reference_roster": True,
            "independent_exact_primal_ridge_fixture": True, "audit_role_injection_refused": True,
            "quota_deficit_refused": True, "wrong_prior_reserve_commitment_refused": True}


def full_shape(geo, e539):
    # E539's original generated 1,340-case geometry is reusable and has no source rows.
    if not (Path(e539.__file__).parent / 'fixture_e539.py').is_file():
        raise AssertionError('pinned E539 generated source required')
    from fixture_e539 import generated_cases

    cases = generated_cases(geo)
    by_id = {c.component: c for c in cases}
    fake_join = [(c.component, 0, 1, c.historical, tuple(range(c.width))) for c in cases]
    original_reserve = tuple(sorted((c.component for c in cases if not c.historical),
                                    key=lambda c: geo.stable('reserve', c))[:128])
    prior_reserve = geo.commitment(original_reserve)
    roles = work.freeze_roles([(c.component, c.historical) for c in cases], geo, prior_reserve)
    call_log = []
    real_select = work.select

    def audited_selector(geo_arg, role_arg, cases_arg):
        assert role_arg == roles and not set(roles.audit).intersection(call_log)
        assert tuple(call_log) == roles.anchor + roles.reference + roles.candidates
        result = real_select(geo_arg, role_arg, cases_arg)
        assert result[0] is not None and result[1]['sealed_before_audit_features']
        call_log.append('3-selector-seal')
        return result

    def materialize(row):
        call_log.append(row[0])
        return by_id[row[0]]

    work.select = audited_selector
    try:
        result = owner.measure(geo, fake_join, prior_reserve, materialize)
    finally:
        work.select = real_select
    assert tuple(call_log[-129:]) == ('3-selector-seal', *original_reserve)
    assert result['same_original_128_audit_sha256'] == prior_reserve
    assert result['reference_case_count'] == result['original_audit_count'] == 128
    assert result['candidate_pool_count'] == 849 and result['selected_slots'] == 261
    assert result['coupling_secondary_only']['matched_points'] == 128
    summary = result['arm_details']
    assert {arm['total_case_count'] for arm in summary.values()} == {496}
    assert all(arm['exact_width_bin_counts'][256] == 1 for arm in summary.values())
    counts = [Counter(arm['exact_width_bin_counts']) for arm in summary.values()]
    assert counts[0] == counts[1] == counts[2]
    stopped(lambda: owner.measure(geo, [*fake_join[:-1], (*fake_join[-1][:4], range(209))], prior_reserve, materialize),
            'same-e539-one-width246-and-new-candidate-geometry')
    return {"generated_case_count": len(cases), "audit_features_materialized_only_after_three_selector_seals": True,
            "disjoint_generated_reference_audit_reduced_pool_counts": [128, 128, 849], "identical_matched_slots": 261,
            "arm_total_each": 496, "common_width_246_anchor_each": 1,
            "whole_reference_gain_telescope_replayed": True, "untouched_audit_fit_only_gate": result['decision'],
            "target_vs_hash_audit_effect_rounded": round(result['target_minus_hash_audit_residual_reduction'], 10)}


def original_contrast_equivalence(geo, prev):
    rng = np.random.default_rng(545111)
    q = rng.random((4, 384), dtype=np.float32)
    k = rng.random((17, 384), dtype=np.float32)
    ids = np.array([1, 0])
    refs = np.array([2, 5, 7, 1, 9, 4, 6, 3, 12, 13, 10, 15], dtype=np.int32)
    entry = ('generated-x', 0, 1, True, refs, {0, 2, 3, 5}, {1, 2, 8}, [0, 3, 5], [1, 8])
    joined = [(f"generated-coordinate-{i}", entry[1], entry[2], i < 235, *entry[4:]) for i in range(1340)]
    old = prev.feature_cases(ids, q, k, joined, geo)[0]
    new = owner.one_case(joined[0], ids, q, k, geo)
    assert (old.component, old.historical, old.ordered_support_sizes, old.common, old.width) == (
        new.component, new.historical, new.ordered_support_sizes, new.common, new.width)
    assert old.query_delta.tobytes() == new.query_delta.tobytes() and old.key_delta.tobytes() == new.key_delta.tobytes()
    return True


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('e539', type=Path)
    p.add_argument('e525_v2', type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        e539 = owner.e539_source(args.e539)
        wire, prev, geo = e539.pinned_modules(args.e525_v2)
        data = {"study": owner.STUDY, "generated_only": True, "passed": True,
                "exact_original_single_case_contrast_parity": original_contrast_equivalence(geo, prev),
                "small_controls": controlled(geo), "full_shape": full_shape(geo, e539)}
    print(wire.emit(data).decode('ascii'), end='')


if __name__ == '__main__':
    main()
