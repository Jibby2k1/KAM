"""Independent aggregate-only audit of E309 custody, exact arithmetic and registered text stop."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

SOURCE='1aef7a2a2c9813e09e401930d10128715f07f5ac2d66cf18aee6620e1179d199'
RANKS='c50f5a771541e942963aacec2a26b4fb926c722d7cced23d259930c905081093'
RESULT='6f11bafecff2cad2dfee92ec4df3fbe0bd42348dad66243b855993577f7d5743'
CHANGED='changed'
STABLE='stable_with_positively_later_higher_version'
ALL='all_development'
METHODS=('global_hash','package_name_hash','bm25_literal','typed_package_cutoff')


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def exact(path,pin):
    raw=path.read_bytes()
    need(sha256(raw).hexdigest()==pin,'immutable safe result identity changed')
    return json.loads(raw)


def verify(s,r,g):
    need(s['role']==r['role']==g['role']=='development' and s['study']==r['study']==g['study'] and
         g['source_receipt_sha256']==r['source_receipt_sha256']==SOURCE and
         r['reader_wire_sha256']==s['reader_sha256'] and g['ranking_receipt_sha256']==RANKS and
         s['status']=='development_native_roles_sealed' and
         r['status']=='candidate_rankings_frozen_before_truth_join' and
         g['status']=='development_retained_baselines_complete','source, rank and scorer custody mismatch')
    need(s['held_event_payloads_or_labels_decoded']==r['held_or_scorer_role_file_reads']==
         g['held_reader_or_scorer_roles_released']==g['model_or_gpu_calls']==g['hpg_transfers']==
         g['native_rows_or_ids_in_aggregate']==0 and g['development_scorer_role_reads']==1,
         'no-held or scorer-side reading count changed')
    need(s['bank_native_rows']==r['readable_corpus_records_per_endpoint']==258 and
         s['endpoint_questions']==r['endpoints']==42 and s['paired_cases']==21 and
         s['opaque_truth_class_counts']=={CHANGED:12,STABLE:9} and
         g['reader_corpus_role_counts']=={'development_rows':258,'held_rows':0,
                                         'development_pairs':21,'development_endpoint_queries':42} and
         g['full_bank_row_references_per_arm']==258*42 and r['exact_physical_budgets']==[4,8,16] and
         tuple(r['retrieval_arms'])==METHODS and
         g['topk_logical_row_references_per_arm']=={'4':168,'8':336,'16':672},
         'predeclared development widths or fixed source query-pair roles changed')
    full=g['complete_bank_outcomes']
    ret=g['fixed_physical_budget_retrieval']
    for group,count in ((CHANGED,12),(STABLE,9),(ALL,21)):
        for section in (full,ret):
            for cell in section[group].values():
                pair=cell['pair_strict']
                endpoints=cell['endpoint_exact']
                cover=cell['endpoint_coverage']['hits']
                need((pair['rows'],endpoints['rows'])==(count,2*count) and 0<=pair['hits']<=count and
                     2*pair['hits']<=endpoints['hits']<=cover<=2*count and
                     cell['wrong_answered_endpoints']==cover-endpoints['hits'] and
                     cell['abstention_count']==2*count-cover,'paired metric rate arithmetic disagrees')
                if section is ret:
                    have=cell['answer_present_pair']['hits']
                    cert=cell['certificate_visible_pair']['hits']
                    need(0<=cert<=have<=count and pair['hits']<=have and
                         cell['same_raw_wrong_family_rows']<=cell['wrong_family_rows'],
                         'limited-pool success/certificate or confound arithmetic changed')
                else:
                    need(sum(cell['endpoint_reasons'].values())==2*count and
                         cell['interval_overlap_abstentions']<=cell['abstention_count'],
                         'interval-overlap attribution inconsistent with actual abstentions')
    for scope in (full,ret):
        for method,cell in scope[ALL].items():
            for metric in ('pair_strict','endpoint_exact','endpoint_coverage'):
                need(cell[metric]['hits']==sum(scope[arm][method][metric]['hits'] for arm in (CHANGED,STABLE)),
                     'paired complete denominator role counts disagree by class')
    expected_full={'typed_numeric':(21,42,0),'typed_independent':(21,42,0),'typed_latest_time':(20,41,1),
                   'unfiltered_latest_time':(0,2,0),'cutoff_blind_numeric':(0,6,0),
                   'scorer_only_current_version_guess':(0,6,0),'civil_as_utc_numeric':(21,42,0)}
    actual={m:(x['pair_strict']['hits'],x['endpoint_exact']['hits'],x['interval_overlap_abstentions']) for m,x in full[ALL].items()}
    need(actual==expected_full,'typed scope, latest-time and unfiltered overlap counts changed')
    need([{k:ret[k]['bm25_literal_k8']['answer_present_pair']['hits'] for k in (CHANGED,STABLE)},
          ret[ALL]['package_name_hash_k8']['pair_strict']['hits'],
          ret[ALL]['typed_package_cutoff_k8']['certificate_visible_pair']['hits']]==
         [{CHANGED:5,STABLE:7},18,14],'paired top8 counts changed')
    decision=g['registered_decision']
    pairs=g['paired_discordance'][ALL]['BM25_vs_literal_package_hash_k8']
    need(decision['BM25_k8_pair_answer_presence']=={CHANGED:5,STABLE:7} and
         decision['k8_changed_floor']==8 and decision['k8_controlled_stable_floor']==6 and
         decision['BM25_and_name_hash_candidate_and_answer_ceiling'] is decision['development_text_gate_passed'] is False and
         decision['independent_full_typed_exact_42_all'] is True and pairs['a_only']==0 and pairs['b_only']==6 and
         pairs['two_sided_exact_sign_p']==2/(2**6),'prespecified empirical text stop or exact paired p changed')
    return {'status':'verified_safe_development_metrics_only','result_sha256':RESULT,
            'registered_text_gate_passed':False,'complete_typed_endpoints':42,'BM25_k8_changed_stable':[5,7],
            'native_id_or_held_inputs_read_by_verifier':0}


def main():
    p=ArgumentParser(description=__doc__)
    for field in ('source','ranks','result'):
        p.add_argument('--'+field,type=Path,required=True)
    a=p.parse_args()
    value=verify(exact(a.source,SOURCE),exact(a.ranks,RANKS),exact(a.result,RESULT))
    print(json.dumps(value,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
