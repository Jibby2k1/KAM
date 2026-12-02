"""Recheck count-only E270 lineage and gates without opening any native items."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EXPECTED={
    'transport':'3c4d45f3fb85cd4e9f0c92e787ab8be1cb54790efa34fac78dafc0f680610170',
    'unprojected_source':'51c0cfa70948c6336aa7ad882c3274982ae65cd2bb8a8c8998d4629fc5c1d6c4',
    'scoped_source':'dd1cb3032f5c8932e6b4e0109e4e80981dd3bcf2651becef290f7c88447d97ee',
    'option_roles':'0c8ec570c8aabc04af30fb8d92cce8002dc81e0844f1b8b8779c4099e447438c',
}
ASSIGN='77f6e3877791aeef1c9ff28f55fd66c606f5431d0fdc70ba48d5aeee2b4e9fc1'
ROLE_NAMES=('train','validation','test')
PYFILES={'transport':'transport-safe.json','unprojected_source':'source-census-no-obqa.safe.json',
         'scoped_source':'source-census-with-obqa.safe.json','option_roles':'role-receipt-safe.json'}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(leaf, expected):
    data=(ROOT/leaf).read_bytes()
    need(sha256(data).hexdigest()==expected,'safe source or structural receipt digest changed')
    return json.loads(data)


def total_for(report, labels):
    return sum(report.get(k,0) for k in labels)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--evidence-sha256',required=True)
    args=p.parse_args()
    reports={name:read(leaf,EXPECTED[name]) for name,leaf in PYFILES.items()}
    t=reports['transport']
    plain=reports['unprojected_source']
    augmented=reports['scoped_source']
    sides=reports['option_roles']
    native=read('evidence-structure-safe.json',args.evidence_sha256)
    need(t['archive_bytes']==2821345 and t['members_decompressed']==t['native_labels_decoded']==0,
         'opaque transport contract changed')
    need(plain['cross_corpus_projection_scope']=='unavailable' and
         augmented['cross_corpus_projection_scope']=='E252 official dev/test plus all E264 reviewer clues' and
         augmented['openbookqa_reservations_sha256']==ASSIGN and
         augmented['transport_sha256']==plain['transport_sha256']==EXPECTED['transport'] and
         augmented['decoded_member_sha256']==plain['decoded_member_sha256'] and
         augmented['native_answers_or_options_decoded']==plain['native_answers_or_options_decoded']==0 and
         augmented['whole_components_shared_by_official_roles']==plain['whole_components_shared_by_official_roles']==
             {'train_test':24,'train_validation':20,'validation_test':0},'original and scoped source chain changed')
    census=augmented['role_source_counts']
    need([census[r]['official_rows'] for r in ROLE_NAMES]==[11679,1000,1000] and
         [census[r]['nonempty_support'] for r in ROLE_NAMES]==[10481,887,884] and
         [census[r]['direct_openbookqa_stem_overlaps'] for r in ROLE_NAMES]==[1,0,0] and
         [census[r]['direct_openbookqa_fact_overlaps'] for r in ROLE_NAMES]==[2,0,1] and
         [census[r]['openbookqa_exact_clean_components'] for r in ROLE_NAMES]==[11474,1000,998],
         'known corpus row and lineage counters changed')
    need(sides['status']=='local_author_roles_sealed' and sides['first_label_free_source_sha256']==EXPECTED['scoped_source'] and
         sides['native_train_labels_decoded']==sides['cluster_transfers']==sides['model_inference_runs']==0,
         'native source authority or nonmodel custody contract changed')
    for role,expected in [('validation',(2,3)),('test',(9,9))]:
        d=sides['role_seals'][role]
        metrics=d['position_and_ambiguity_counts']
        need(d['rows']==1000 and [metrics[x] for x in 'ABCD']==[250]*4 and
             (metrics['nonunique_exact_display_options'],metrics['nonunique_normalized_options'])==expected,
             'fixed official four-option roster changed')
    need(native['source_census_sha256']==EXPECTED['scoped_source'] and native['owner_blind_option_receipt_sha256']==EXPECTED['option_roles'] and
         native['native_truth_or_targets_opened']==native['native_model_calls']==native['held_prompts_or_pairs_written']==0 and
         native['semantic_capacity_qualified'] is None and set(native['roles'])=={'validation','test'},
         'source evidence stage crossed protected score or output boundaries')
    gates={}
    for key,floor in [('validation',48),('test',96)]:
        row=native['roles'][key]
        matches=row['maximum_matched_components']
        candidates=row['candidate_target_components']
        counters=row['screen_counts']
        attrition=('source_component_reserved','no_natural_support_sentence','ambiguous_repeat_option',
                   'rows_with_matched_geometry','rows_without_matched_geometry')
        need(total_for(counters,attrition)==1000 and 0<=matches<=candidates<=counters.get('rows_with_matched_geometry',0) and
             matches<=row['available_donor_components']<=row['available_donor_sentences'] and
             row['structural_floor']==floor and row['passed'] is (matches>=floor), 'structural count conservation or floor decision mismatch')
        gates[key]={'matches':matches,'floor':floor,'passed':row['passed']}
    passed=all(x['passed'] for x in gates.values())
    need(native['status']==('structural_capacity_qualified' if passed else 'structural_capacity_stop'),
         'joint evidence floor admission disagreement')
    print(json.dumps({'status':'safe_aggregate_only_verification_passed','native_case_rows_opened':0,
                      'scoped_source_sha256':EXPECTED['scoped_source'],'option_roles_sha256':EXPECTED['option_roles'],
                      'evidence_aggregate_sha256':args.evidence_sha256,'structural_gates':gates},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
