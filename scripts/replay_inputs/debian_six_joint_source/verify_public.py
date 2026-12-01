"""Verify the six-block public source package with no publisher or private files."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
SCRIPTS = BASE.parent
RESULTS = BASE.parents[2]/'results/general_benchmarks_evidence_loss'
JOINT = RESULTS/'ld-debian-six-joint-source-qualification.json'
JOINT_SHA = 'd42804c0d15a2c80f6ea0e53b09a1c6638cb1e8d0a678b966ab8aa9a3a841882'
REJOIN_SHA = '00d128c91f849bb55e4946b1f5fcf3cc1e182682f437e44f38eae50e6c2b075b'
IMPACT_SHA = '3f9ac0ca7dd5a58e0ab153cbc3cd5305af90089003ced1371ee1960fb029d737'
MIXED = RESULTS/'ld-debian-bookworm-five-view-wire-smoke.json'
MIXED_SHA = '35cde1704adaffe000277c6dc875d0fe4a712159bccf4e359dfa7da043213236'


def check(path, digest):
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == digest, path.name
    return payload


def verify():
    joint = json.loads(check(JOINT, JOINT_SHA))
    rejoin = json.loads(check(BASE/'protected-phase-rejoin.json', REJOIN_SHA))
    impact = json.loads(check(BASE/'protected-comparison-impact.json', IMPACT_SHA))
    fixture = json.loads(check(MIXED, MIXED_SHA))
    check(BASE/'archive/verify_phase_protection.py', rejoin['verifier_code_sha256'])
    check(BASE/'archive/verify_protection_impact.py', impact['audit_code_sha256'])
    check(BASE/'check_mixed_bookworm_views.py', fixture['fixture_code_sha256'])
    source_paths = {'bookworm_codec': 'debian_revision_bookworm',
                    'debian_revision_codec': 'debian_revision_bounded_codec',
                    'delete_adapter': 'debian_revision_delete_v2'}
    for name, folder in source_paths.items():
        check(SCRIPTS/folder/(name+'.py'), fixture['source_sha256'][name])
    assert rejoin['plan_sha256'] == joint['plan_sha256']
    assert rejoin['fit_development_old_scope_remains_immutable'] and not rejoin['any_new_evaluation_cases_or_outcomes_opened']
    old = rejoin['old_fit_development_union']
    updated = rejoin['updated_fit_development_union_protected_from_all_roles']
    assert sum(rejoin['old_fit_development_groups_by_phase'].values()) == old == 9280
    assert sum(rejoin['updated_fit_development_groups_by_phase'].values()) - updated == rejoin['fit_development_internal_overlap_under_updated_grouping'] == 5
    assert updated == joint['source_family_protection']['combined_fit_development_groups_after_recoalescing'] == 9266
    assert impact['plan_sha256'] == joint['plan_sha256']
    assert impact['protected_phase_rejoin_sha256'] == REJOIN_SHA and not impact['historical_scope_and_scores_changed']
    assert impact['all_changed_components_scope_count'] == 5
    assert impact['overlap_groups_with_direct_comparison_role_in_both_phases'] == 0
    assert impact['overlap_groups_with_direct_comparison_role_in_development'] == 1
    phases = impact['fit_development_affected_comparison_counts']
    for phase in phases.values():
        assert phase['affected_cases_any_direct_role'] + phase['affected_cases_background_only'] == phase['affected_cases_any_role']
        assert phase['affected_cases_any_role'] + phase['clean_cases_under_updated_grouping'] == phase['original_cases']
    fit, dev = phases['fit'], phases['development']
    assert (fit['affected_cases_any_role'], dev['affected_cases_any_role']) == (101, 150)
    assert (fit['affected_cases_any_direct_role'], dev['affected_cases_any_direct_role']) == (0, 7)
    assert (dev['query_target_affected_cases'], dev['alternate_control_affected_cases'], dev['sham_donor_affected_cases']) == (4, 4, 3)
    assert impact['row_only_development_purge_if_prior_fit_is_preserved'] == {
        'purged_development_cases':150, 'retained_development_cases':778, 'retained_development_blocks':4}
    assert fixture['views_compared_by_selected_alternate'] == {'trixie':80,'bookworm':80}
    assert fixture['observation_events_per_view'] == 132 and fixture['bytes_per_padded_event'] == 256
    assert fixture['retained_bytes'] == 131*227 and fixture['exact_typed_map_restored_after_every_view']
    assert fixture['both_same_name_alternate_values_preserved_in_every_view']
    assert fixture['all_views_have_fixed_identical_prefix_suffix_and_query_within_fixture']
    sys.path.insert(0, str(BASE/'archive'))
    import verify_aggregate as archived
    with TemporaryDirectory(prefix='debian-six-joint-public-') as directory:
        stage = Path(directory)
        for name in ('plan.json','transfer-ledger.json'):
            shutil.copyfile(BASE/name, stage/name)
        for name in ('qualify.py','acquire.py'):
            shutil.copyfile(BASE/'archive'/name, stage/name)
        shutil.copyfile(JOINT, stage/'aggregate-receipt.json')
        archived.ROOT = stage
        archived.verify()
    print('Public six-block aggregate, protected-phase impact, and generated wire fixture verified.')


if __name__=='__main__':
    verify()
