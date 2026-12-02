"""Validate E287 source-only counts and decisions without reading native rows."""

from argparse import ArgumentParser
import json
from pathlib import Path

import prepare_e287 as study


def nonnegative(row):
    return isinstance(row,dict) and all(type(v) is int and v>=0 for v in row.values())


def verify(raw):
    a=json.loads(raw)
    floor=study.ROWS
    matches=a['maximum_matched_components']
    candidates=a['candidate_target_components']
    val=a['screen_counts']
    donor=a['donor_screen_counts']
    graph=a['candidate_graph_counts']
    study.need(a['study']==study.STUDY and a['role']=='validation' and
               a['status']==('structural_capacity_qualified' if matches>=floor else 'structural_capacity_stop') and
               a['semantic_capacity_qualified'] is None and a['planned_review_pairs']==(floor if matches>=floor else 0) and
               (a['maximum_width_including_answer'],a['floor'])==(study.MAX_WIDTH,floor) and
               a['unit']=='publisher_complete_support_field' and an_ints(a),
               'prospectively locked stage or threshold disagrees with outcome')
    study.need(a['source_census_sha256']==study.SOURCE_CENSUS and
               a['e270_role_receipt_sha256']==study.ROLE_RECEIPT and
               a['e286_stage_sha256']==study.E286_STAGE and a['e286_registered_stop_sha256']==study.E286_DECISION and
               a['protocol_sha256']==study.PROTOCOL and a['rubric_sha256']==study.RUBRIC and
               a['previous_target_components_reserved']==a['previous_donor_components_reserved']==48 and
               a['previous_source_clues_reserved']==96 and
               a['official_test_question_support_projection_reused_for_source_reservations'] is True and
               all(a[k]==0 for k in ('official_test_option_answer_reader_or_scorer_openings','validation_truth_reads',
                                      'network_calls','model_or_gpu_calls','native_label_decodes','cluster_transfers')),
               'prior source role, reserved components or custody changed')
    study.need(all(nonnegative(x) for x in (val,donor,graph)) and sum(val.values())==a['source_rows']==1000 and
               sum(donor.values())==11679 and
               matches<=min(candidates,a['bank_components']) and candidates<=val.get('row_has_candidate',0) and
               val.get('row_has_candidate',0)<=graph.get('fully_matched_candidate_edges',0)<=
               graph.get('question_matched_candidate_edges',0) and
               a['bank_components']<=a['bank_complete_supports']<=donor.get('eligible_before_complete_paragraph_dedup',0),
               'source, donor or pairing aggregate conservation mismatch')
    return {'status':'source_counts_replay_verified','capacity_sha256':study.pin(raw),'role':'validation',
            'structural_gate_passed':matches>=floor,'matched_components':matches,'planning_floor':floor,
            'native_rows_or_answers_opened_by_verifier':0}


def an_ints(row):
    return all(type(row[key]) is int and row[key]>=0 for key in ('maximum_matched_components','candidate_target_components',
                                                                 'bank_components','bank_complete_supports',
                                                                 'source_rows','planned_review_pairs'))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--capacity',type=Path,required=True)
    parser.add_argument('--capacity-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    study.source_pins()
    result=verify(study.checked(a.capacity,a.capacity_sha256,65536))
    study.write(a.output,study.pack(result))
    print(study.pack(result).decode(),end='')


if __name__=='__main__':
    main()
