"""Verify source-only controls decision arithmetic using only its aggregate files."""
import json
from hashlib import sha256
from pathlib import Path

from audit_controls import CLASSES, PLAN_SHA, ROOT


def path_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def check_record(record, role_size):
    rows=record['source_class_rows']
    groups=record['distinct_direct_role_families']
    exact=record['exact_family_only_packing_capacity']
    cues=record['distinct_normalized_cues']
    upper=record['upper_bound_with_cue_and_package_constraints']
    assert 0 <= exact <= min(groups//role_size,rows)
    assert cues <= rows and upper==min(exact,cues)


def verify():
    plan_path=ROOT/'plan.json'
    assert path_sha(plan_path)==PLAN_SHA
    plan=json.loads(plan_path.read_bytes())
    repository=ROOT.parents[2]
    result=repository/'results/general_benchmarks_evidence_loss/ld-debian-development-observed-controls.json'
    assert path_sha(result)=='7055877695f96a46a8e3cacdb498ccf71a26b6336e52007939e905b04131ecf1'
    receipt=json.loads(result.read_bytes())
    assert receipt['prospective_plan_sha256']==PLAN_SHA
    assert receipt['audit_code_sha256']==path_sha(ROOT/'audit_controls.py')
    assert receipt['signed_development_index_objects_verified']==14 and receipt['development_imports']==5
    assert receipt['new_source_transfer_bytes']==receipt['heldout_queries_labels_or_episodes_opened_or_created']==0
    assert len(plan['requested_development_imports'])==5
    grouping=receipt['corrected_grouping']
    assert grouping['partition_coarsening_verified_on_all_development_source_names']
    assert grouping['corrected_observed_old_fit_families_excluded_from_every_new_source_role']==4526
    assert grouping['shared_historical_fit_development_components_included_in_exclusion']==5
    old=receipt['original_exact_temporal_rules']
    assert old['same_rules_gate_remaining_impossible_after_union_only_family_correction_and_fit_exclusion']
    upper=old['best_certified_group_count_ceilings_across_two_capture_disjoint_blocks']
    assert upper['duplicate_synopsis']==21 and upper['provides_collision']==11
    temporal=receipt['observed_as_of_temporal_membership_with_fit_exclusion']
    for lane,availability in temporal['class_availability'].items():
        size=1 if lane==CLASSES[-1] else 2
        assert len(availability['each_block'])==4
        for record in availability['each_block']:
            check_record(record,size)
        check_record(availability['across_four_blocks_without_capture_independence_credit'],size)
        if size==2:
            strata=(availability['common_fixed_address_store_by_block'],
                    availability['common_store_and_genuine_version_edit_by_block'],availability['each_block'])
            assert all(len(stratum)==4 for stratum in strata)
            for common,edit,all_rows in zip(*strata):
                check_record(common,2)
                check_record(edit,2)
                assert edit['exact_family_only_packing_capacity']<=common['exact_family_only_packing_capacity']<=all_rows['exact_family_only_packing_capacity']
    pairs=temporal['capture_disjoint_pairs']
    assert [pair['disjoint_blocks'] for pair in pairs]==[[1,3],[1,4],[2,4]]
    for pair in pairs:
        left,right=pair['disjoint_blocks']
        local_caps=[temporal['class_availability'][lane]['each_block'][block-1]['upper_bound_with_cue_and_package_constraints']
                    for lane in CLASSES for block in (left,right)]
        pair_caps=[side['upper_bound_with_cue_and_package_constraints'] for side in pair['class_capacities'].values()]
        assert (min(local_caps)<12 or min(pair_caps)<24)==pair['registered_capacity_proven_impossible']
        counts=pair['independent_joint_witness']['counts_by_cell']
        assert len(counts)==6 and all(0<=value<=12 for value in counts.values())
        assert pair['independent_joint_witness']['each_required_cell_filled']==all(value==12 for value in counts.values())
    assert temporal['joint_temporal_controls_gate_disproven']==all(pair['registered_capacity_proven_impossible'] for pair in pairs)
    assert temporal['joint_temporal_controls_gate_verified']==any(pair['independent_joint_witness']['each_required_cell_filled'] for pair in pairs)
    single=receipt['single_signed_snapshot_version_free_alternative']
    assert single['five_capture_choice_ordinal']==5 and not single['temporal_publication_independence_claimed']
    for lane,cap in single['class_capacity'].items():
        check_record(cap,2 if lane.endswith('_two') else 1)
        assert single['verified_joint_catalog_witness']['counts_by_cell'][lane]<=cap['upper_bound_with_cue_and_package_constraints']
    assert single['verified_joint_catalog_witness']['total_independent_source_rows']==sum(single['verified_joint_catalog_witness']['counts_by_cell'].values())
    print('Source-only observed-membership decision arithmetic and scope verified.')


if __name__=='__main__':
    verify()
