"""Exact source replay and owner-local aggregate-only CRAN cutoff feasibility."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'upstream'))

import bulk_membership_e305 as roster
import headers_e305 as headers
import verify_safe_e305 as verify
import join_clocks_e302 as clocks
from acquire_e299 import E296,Stop as ActionStop,capture,read_expect
from action_census_e299 import version_num
from xdr_e299 import Reader,Unsupported,inflate
from xdr_filename_projection_e305 import project

STUDY='kam-e307-cran-broad-retained-roster-clock-join-v1'
PROTOCOL='54662d696b0dcf0cbf36b6cf4217fb49f6d44db38992a77811eef957cf3048de'
E305=verify.RESULT
E299='7dabc17d59e6f1be8ee2bc50e32abff3f4e093f47531795e44bab602c54a62a6'
E305_SELECTED='1c27141c3f475176207c51f4b855f65b7119e795ec28c99c16922692131b2fa2'
BODY=clocks.BODY


def committed_roster(a,wire):
    headers.scope()
    heads=verify.read(a.bulk_head_receipt,verify.HEAD)
    earlier=verify.read(a.bulk_receipt,E305)
    verified=verify.verify(heads,earlier)
    headers.require(verified['qualified_name_groups_by_role']==[32,32] and verified['independent_direct_pair_checks']==12,
                    'prior membership certification absent')
    pins=roster.read_heads(a.bulk_head_receipt)
    old_names,old_families=roster.prior_rosters(a)
    original={(r['object_role'],i%2):r['sha256'] for i,r in enumerate(earlier['all_bulk_transport_receipts'])}
    filename={}
    for role in headers.NAMES:
        raw=roster.exact_body(wire,role,pins[role])
        rds_shas={r['sha256'] for r in wire.rows if r['object_role']==role}
        headers.require(len(rds_shas)==1 and rds_shas=={original[role,0],original[role,1]},'stale original E305 binary body')
        filename[role],shape=project(raw,role)
        headers.require(shape==earlier['bulk_inert_projection'][role],'original E305 inert metadata schema changed')
    now,old,invalid,shape=roster.identities(filename['current'],filename['archive'])
    roles,mapped=roster.shortlist(now,old,invalid,old_names,old_families)
    headers.require(mapped==earlier['membership_selection_aggregate'] and shape==earlier['native_typed_catalog_attributes'] and
                    mapped['full_selected_exact_retained_membership_sha256']==E305_SELECTED and
                    mapped['preclock_selected_family_counts']=={'development':32,'held':32} and
                    len(old_names)==27 and len(old_families)==23 and len({g for v in roles.values() for g,p in v})==64 and
                    sum(x['body_bytes'] for x in wire.rows)==earlier['bulk_body_bytes'],
                    'previous full raw membership, reservation groups or selected roles diverge')
    carriers={}
    for role,entries in roles.items():
        carriers[role]=[{'name':p,'retained_archive_raw_versions':old[p],'current_raw_version':now[p][0],
                         'current_explicit_dcf_utc':None} for _,p in entries]
    return carriers,mapped


def endpoint_diagnosis(p,observations,cutoff):
    order=sorted((version_num(x),x) for x in (*p['retained_archive_raw_versions'],p['current_raw_version']))
    if len({k for k,_ in order})!=len(order):
        return 'retained_rank_alias_conflict'
    strongest_unresolved=None
    best_possible=None
    definite=None
    for rank,raw in order:
        stamps=observations.get(raw)
        stamp=None
        if not stamps:
            issue='missing_exact_possible_competitor_clock'
        elif len(stamps)!=1 or None in stamps:
            issue='conflicting_or_invalid_possible_competitor_clock'
        else:
            stamp=next(iter(stamps))
            issue='highest_possible_interval_crosses_boundary'
        if stamp is None or stamp.lower<=cutoff:
            best_possible=raw
            strongest_unresolved=issue
        if stamp is not None and stamp.upper<=cutoff:
            definite=raw
    valid={k:next(iter(times)) for k,times in observations.items() if len(times)==1 and None not in times}
    verified=clocks.answer(order,valid,cutoff)
    headers.require((best_possible if best_possible==definite else None)==verified,'independent endpoint result diverges from inherited')
    if verified is not None:
        return 'certified_maximum_raw_version'
    if best_possible is None:
        return 'no_possibly_eligible_retained_version'
    return strongest_unresolved


def aggregates(carriers,observations):
    grade=clocks.grade(carriers,observations)
    diagnostics={}
    for role,rows in carriers.items():
        cutoff_counts={}
        for cut in clocks.ROLE_WINDOWS[role]:
            counts=Counter(endpoint_diagnosis(p,observations[p['name']],cut) for p in rows)
            stage=grade[role]['retained_clock_census']
            value=stage.get('first_cutoff_certified' if not cutoff_counts else 'second_cutoff_certified',0)
            headers.require(sum(counts.values())==32 and counts['certified_maximum_raw_version']==value,
                            'role endpoint census does not reproduce inherited finite case denominator')
            cutoff_counts[cut.date().isoformat()]=dict(counts)
        diagnostics[role]=cutoff_counts
    return grade,diagnostics


def project_actions(raw,prior,picks):
    data,typing=inflate(raw)
    xdr=Reader(data)
    shape=xdr.layout()
    obs,coverage=clocks.row_sources(xdr.projected_rows(shape),picks)
    existing=prior['native_projection']
    headers.require(typing==existing['compression'] and shape.kind==existing['serialized_r_table_kind'] and
                    shape.count==existing['rows'] and coverage['all_native_publish_rows_walked']==existing['action_counts']['publish'] and
                    shape.version==existing['r_xdr_format_version'] and 'User' in shape.names and
                    existing['user_column_present_and_skipped_without_decoding'],
                    'exact E299 projected native action framing or calibration changed')
    return coverage,*aggregates(picks,obs)


def main():
    p=ArgumentParser(description=__doc__)
    for key in ('bulk-head-receipt','bulk-receipt','e293-anchor-roster','e302-anchor-roster',
                'action-head-receipt','action-receipt','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    headers.require(headers.digest((HERE/'PROTOCOL_E307.md').read_bytes())==PROTOCOL,'prospective join source protocol changed')
    roster.direct.checked_directory(a.output.parent)
    headers.require(not a.output.exists(),'fresh owner-local aggregate required')
    old_action=roster.checked(a.action_receipt,E299)
    attempted_membership=headers.Client(4,20)
    action_wire=[]
    stage='verify_earlier_membership_and_replay'
    picked=None
    qualified=False
    error=None
    result=None
    paired=None
    source=None
    try:
        carriers,picked=committed_roster(a,attempted_membership)
        stage='registered_exact_action_transport'
        target=read_expect(a.action_head_receipt)
        headers.require(old_action['e296_receipt_sha256']==E296 and old_action['two_exact_GET_bodies_match'] is True and
                        all(x['sha256']==BODY for x in old_action['transport_receipts']) and
                        old_action['status']=='official_action_source_census_complete',
                        'prior authorized native publish action result does not match pinned body')
        raw=capture(target,action_wire)
        headers.require({x['sha256'] for x in action_wire}=={BODY},'not the exact prior action representation')
        stage='inert_projection_and_registered_role_cutoff'
        source,result,paired=project_actions(raw,old_action,carriers)
        del raw,carriers
        qualified=all(r['passes_minimum'] for r in result.values())
        stage='complete'
    except (ValueError,ActionStop,Unsupported,EOFError,MemoryError,OverflowError,OSError) as exc:
        error=type(exc).__name__
    study={'study':STUDY,'status':'broad_native_source_clock_feasible' if qualified else 'broad_native_source_clock_stop',
           'prospective_protocol_sha256':PROTOCOL,'E305_bulk_receipt_sha256':E305,'E299_action_receipt_sha256':E299,
           'last_stage':stage,'fixed_safe_parser_or_transport_error':error,'source_qualification_passed_both_roles':qualified,
           'exact_preclock_membership_commitment_sha256':None if picked is None else E305_SELECTED,
           'bulk_transport_receipts':attempted_membership.rows,'action_transport_receipts':action_wire,
           'unchanged_raw_family_counts':None if picked is None else picked['preclock_selected_family_counts'],
           'action_projection_census':source,'family_role_results':result,'typed_endpoint_ambiguity':paired,
           'certified_individual_label_wires_released':0,'benchmark_or_model_evaluation_rows':0,
           'raw_bodies_or_native_rows_written':0,'source_public_user_values_decoded':0,'distribution_bytes_read':0,
           'official_archive_mtime_used_as_clock':False,'raw_candidate_reselection_after_actions':0,
           'model_calls':0,'hpg_transfers':0}
    stored=headers.pack(study)
    with a.output.open('xb') as out:
        out.write(stored)
    a.output.chmod(0o600)
    print(headers.pack({'status':study['status'],'stage':stage,'safe_sha256':headers.digest(stored)}).decode(),end='')


if __name__=='__main__':
    main()
