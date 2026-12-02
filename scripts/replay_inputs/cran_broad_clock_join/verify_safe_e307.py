"""Independent aggregate-only checks of the inherited two-role class and endpoint gates."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

RESULT='6986013f68ec7233d188260f8cb2a5b836600d358d3505fe71a56637c64d6896'
E305='f055855fbdf9f1f586321b2d5eb803403eb15e5badf394d125ebd228e3663ba7'
E299='7dabc17d59e6f1be8ee2bc50e32abff3f4e093f47531795e44bab602c54a62a6'
MEMBER='1c27141c3f475176207c51f4b855f65b7119e795ec28c99c16922692131b2fa2'
EXPECTED={'development':(258,12,9,4,7,('2025-01-01','2025-07-01'),(25,26)),
          'held':(245,4,13,13,2,('2025-07-01','2026-01-01'),(30,31))}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read(path,digest):
    data=path.read_bytes()
    need(sha256(data).hexdigest()==digest,'registered aggregate bytes changed')
    return json.loads(data)


def verify(result,prior,action):
    need(result['fixed_safe_parser_or_transport_error'] is None and result['last_stage']=='complete' and
         result['exact_preclock_membership_commitment_sha256']==MEMBER==
         prior['membership_selection_aggregate']['full_selected_exact_retained_membership_sha256'] and
         result['E305_bulk_receipt_sha256']==E305 and result['E299_action_receipt_sha256']==E299 and
         result['unchanged_raw_family_counts']==prior['membership_selection_aggregate']['preclock_selected_family_counts'] and
         result['bulk_transport_receipts']==prior['all_bulk_transport_receipts'] and
         result['action_transport_receipts']==action['transport_receipts'],
         'exact membership and native action prerequisites have not all replayed')
    need(result['certified_individual_label_wires_released']==result['benchmark_or_model_evaluation_rows']==
         result['raw_bodies_or_native_rows_written']==result['source_public_user_values_decoded']==
         result['distribution_bytes_read']==result['raw_candidate_reselection_after_actions']==
         result['model_calls']==result['hpg_transfers']==0 and result['official_archive_mtime_used_as_clock'] is False,
         'out-of-scope written identity, evaluation or raw source field')
    join=result['action_projection_census']
    need(join['all_native_publish_rows_walked']==action['native_projection']['action_counts']['publish'] and
         join['selected_package_publish_rows_outside_reconciled_retained_raw_keys']==0 and
         join['publish_rows_matching_exact_retained_raw_keys']==join['publish_rows_for_selected_roster_packages']==503,
         'exact typed action coverage changed')
    gates={}
    for role,(total,changed,stable,uncontrolled,unknown,cutoffs,counts) in EXPECTED.items():
        tab=result['family_role_results'][role]
        hist=tab['case_statuses']
        detail=tab['retained_clock_census']
        diagnostics=result['typed_endpoint_ambiguity'][role]
        need(tab['families']==sum(hist.values())==32 and
             hist==dict(zip(('changed','stable_with_positively_later_higher_version','stable_without_positive_later_higher_control',
                             'unresolved_cutoff_or_no_definite_version'),(changed,stable,uncontrolled,unknown),strict=True)) and
             detail['retained_raw_versions']==detail['retained_versions_one_typed_clock_observation']==total==
             32+prior['membership_selection_aggregate']['selected_archived_raw_version_counts'][role],
             'complete roster or positive class counts do not reconcile')
        need(set(diagnostics)==set(cutoffs) and
             all(diagnostics[cut]=={'certified_maximum_raw_version':n,'no_possibly_eligible_retained_version':32-n}
                 for cut,n in zip(cutoffs,counts,strict=True)) and
             (detail['first_cutoff_certified'],detail['second_cutoff_certified'])==counts,
             'competing source reasons or endpoint totals differ')
        gate=changed>=tab['changed_floor']==2 and stable>=tab['stable_floor']==2
        need(gate is tab['passes_minimum'] and tab['certified_source_cases']==changed+stable,
             'unchanged class floors do not produce registered decision')
        gates[role]={'changed':changed,'controlled_stable':stable,'passes_minimum':gate,
                     'typed_certified_endpoints':list(counts)}
    passed=all(x['passes_minimum'] for x in gates.values())
    need(passed is result['source_qualification_passed_both_roles'] and result['status']==
         ('broad_native_source_clock_feasible' if passed else 'broad_native_source_clock_stop'),
         'joint source qualification does not follow both role floors')
    return {'status':'verified_aggregate_only_cutoff_source_feasibility','result_sha256':RESULT,
            'both_role_gate':passed,'clock_joined_retained_versions':503,'role_decisions':gates,
            'original_source_rows_or_individual_labels_opened_by_verifier':0}


def main():
    p=ArgumentParser(description=__doc__)
    for field in ('join','membership','action'):
        p.add_argument('--'+field,required=True,type=Path)
    a=p.parse_args()
    answer=verify(read(a.join,RESULT),read(a.membership,E305),read(a.action,E299))
    print(json.dumps(answer,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
