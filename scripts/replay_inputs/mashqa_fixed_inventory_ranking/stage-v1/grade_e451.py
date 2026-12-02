"""Owner-only MASH-QA full-inventory grade with source-feasibility strata."""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np

from custody_e451 import (CAP, E448_CAPACITY, E450_STAGE, HELD, LABEL_STUDY, PROTOCOL, RANK_STUDY,
                          ensure_dir, fit0, grade0, handoff, io, need, owner_labels, safe, token_arrays, tokens)
from rank_e451 import PIN_FIELDS, SCHEDULE, selected, shared, verify_source


SEED=451091
DRAWS=20_000


def open_rank(a,source,fit,schedule=SCHEDULE):
    ensure_dir(a.rank,{'rank.safe.json','ranking.private.npz'})
    x=safe(a.rank/'rank.safe.json',a.rank_sha256)
    shape=source['roles'][a.role]
    need(x['study']==RANK_STUDY and x['role']==a.role and x['protocol_sha256']==PROTOCOL
         and x['stage_sha256']==a.stage_sha256 and x['e450_stage_sha256']==E450_STAGE
         and x['e450_handoff_sha256']==a.handoff_sha256 and x['e448_source_capacity_sha256']==E448_CAPACITY
         and x['selection_sha256']==a.selection_sha256 and x['device_type']==fit['device_type']
         and x['arms']==fit0.arms(schedule) and x['query_blind_bit_exact'] is True and x['native_gold_opened'] is False
         and (x['rows'],x['candidates'])==(shape['questions'],shape['candidate_instances']),
         'e451-independent-rank-matched-fit-and-exact-role-seal')
    bind=x['blind_artifacts']
    need(set(bind)==PIN_FIELDS and all(io.pin(z) for z in bind.values())
         and bind['source_safe_sha256']==a.handoff_sha256 and bind['blind_input_sha256']==shape['blind_sha256'],
         'e451-rank-blind-input-provenance')
    tok=tokens(a.role,a.tokens,bind['token_receipt_sha256'],source,a.handoff_sha256)
    need(tok['tokens_sha256']==bind['tokens_sha256'],'e451-bound-original-token-archive')
    _,(qref,kref,_,offsets,_,_)=token_arrays(a.role,a.tokens,tok,source,a.handoff_sha256)
    raw=io.read_bytes(a.rank/'ranking.private.npz',x['score_data_sha256'],CAP)
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        need(len(z.files)==3 and set(z.files)=={'scores','ranked_ordinals','candidate_indptr'}
             and z['candidate_indptr'].dtype==np.int64 and np.array_equal(z['candidate_indptr'],offsets),
             'e451-owner-replayed-rank-numpy-coordinate')
        scores,ranks=z['scores'],z['ranked_ordinals']
    same=grade0.verify_arrays(scores,ranks,offsets,qref,kref,schedule)
    need(same==x['same_query_token_twin_count'],'e451-independent-exact-query-token-duplicates')
    return grade0.Rated({**x, "same_by_component":qref[::2]==qref[1::2]},scores,ranks,offsets)


def capacities(supports):
    widths=np.asarray([len(s) for s in supports],np.int64).reshape(-1,2)
    need(len(widths)>0 and np.all(widths>0),'e451-nonempty-source-support-at-all-endpoints')
    unions=np.asarray([len(set(a)|set(b)) for a,b in zip(supports[::2],supports[1::2],strict=True)],np.int64)
    return widths,unions


def open_key(a,source,rated):
    shape,pins=source['roles'][a.role],source['support_pins'][a.role]
    groups,supports,labels_hash=owner_labels(a.role,a.labels,shape,pins,rated.offsets)
    tw=io.stable_json(io.read_bytes(a.twins,pins['held_twin_key_sha256'],2*1024**2))
    need(set(tw)=={'study','role','blind_sha256','labels_sha256','twins'} and tw['study']==LABEL_STUDY
         and tw['role']==a.role and tw['blind_sha256']==shape['blind_sha256'] and tw['labels_sha256']==labels_hash,
         'e451-locked-E450-role-twin-proof-key')
    components=grade0.verify_twins(tw['twins'],rated.offsets,groups,supports)
    need(len(components)==shape['components'],'e451-one-exact-twin-per-source-component')
    detail=io.stable_json(io.read_bytes(a.strata,pins['held_twin_strata_sha256'],2*1024**2))
    need(set(detail)=={'study','role','held_twin_key_sha256','strata'} and detail['study']==LABEL_STUDY
         and detail['role']==a.role and detail['held_twin_key_sha256']==pins['held_twin_key_sha256']
         and len(detail['strata'])==len(tw['twins']),'e451-exact-E450-source-stratum-key')
    widths,union=capacities(supports)
    for i,row in enumerate(detail['strata']):
        need(type(row) is dict and set(row)=={'component','question_ordinals','union_cardinality','individual_support_cardinalities'}
             and row['component']==groups[2*i] and row['question_ordinals']==[2*i,2*i+1]
             and type(row['union_cardinality']) is int and row['union_cardinality']==union[i]
             and row['individual_support_cardinalities']==widths[i].tolist(),'e451-recomputed-source-support-cardinalities')
    need(int(sum(union<=5))==shape['union_at_most_5'] and int(sum(union>5))==shape['union_above_5'],
         'e451-all-prespecified-source-union-counts-exact')
    return supports,widths,union,pins


def describe(widths,union):
    endpoint=Counter(map(int,widths.ravel()))
    hist=Counter(map(int,union))
    return {'components':len(union),'endpoints':int(widths.size),
            'endpoint_support_cardinality_histogram':{str(k):v for k,v in sorted(endpoint.items())},
            'support_union_histogram':{str(k):v for k,v in sorted(hist.items())},
            'endpoint_support_arity_fits':{str(k):int((widths<=k).sum()) for k in (3,5)},
            'both_endpoint_arities_fit':{str(k):int(np.all(widths<=k,axis=1).sum()) for k in (3,5)},
            'shared_support_union_fits':{str(k):int((union<=k).sum()) for k in (3,5)}}


def practical(matrix):
    x=matrix['paired_comparisons']['true_minus_hybrid']
    boss=x['strict_exclusive']
    decisions={'strict_at_least_5_points':bool(boss['mean']>=.05),
               'strict_crossed_interval_lower_above_zero':bool(boss['crossed_component_fit_seed_95'][0]>0),
               'at_least_four_favorable_fits':bool(boss['positive_paired_seeds']>=4),
               'joint5_crossed_lower_at_least_minus_3_points':bool(x['joint5']['crossed_component_fit_seed_95'][0]>=-.03),
               'ordinary_complete5_crossed_lower_at_least_minus_3_points':bool(
                   x['macro_complete5']['crossed_component_fit_seed_95'][0]>=-.03)}
    return {'passed':all(decisions.values()),'checks':decisions}


def summarize(role,rated,supports,widths,union,*,schedule=SCHEDULE,draws=DRAWS,seed=SEED):
    vectors,exact=grade0.vectors(rated,supports)
    need(np.array_equal(exact,union),'e451-source-union-rank-analysis-exact-composition')
    masks={'all_endpoints':np.ones(len(union),dtype=bool),'support_union_at_most_5':union<=5,'support_union_above_5':union>5}
    results={}
    for name,keep in masks.items():
        feasibility=describe(widths[keep],union[keep])
        if len(union[keep])==0:
            results[name]={'feasibility':feasibility,'metrics':None}
            continue
        report=grade0.aggregate({m:v[:,keep] for m,v in vectors.items()},union[keep],name,
                                int(rated.rank['same_by_component'][keep].sum()),
                                draws=draws,rng_seed=seed,schedule=schedule)
        for key in ('independent_test_source_admission','exploratory_practical_check'):
            report.pop(key)
        results[name]={'feasibility':feasibility,'metrics':report}
    return {'role_summaries':results,'primary_decision':practical(results['all_endpoints']['metrics'])
            if role=='official-test' else None}


def main():
    p=ArgumentParser(description=__doc__)
    shared(p)
    p.add_argument('--role',choices=tuple(HELD),required=True)
    for flag in ('selection','rank','tokens','labels','twins','strata'):
        p.add_argument('--'+flag,type=Path,required=True)
    for flag in ('selection-sha256','rank-sha256'):
        p.add_argument('--'+flag,required=True)
    a=p.parse_args()
    try:
        verify_source(a.stage_sha256)
        s=handoff(a.handoff,a.handoff_sha256,a.e450_stage_sha256)
        fit,_=selected(a,s,a.selection,a.selection_sha256,with_weights=False)
        scores=open_rank(a,s,fit)
        supports,widths,union,pins=open_key(a,s,scores)
        result=summarize(a.role,scores,supports,widths,union)
        report={'study':'kam-mashqa-e451-owner-evidence-grade-v1','protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,
                'role':a.role,'literal_archive_role':'_test' if a.role=='official-test' else '_val',
                'e450_stage_sha256':E450_STAGE,'e450_handoff_sha256':a.handoff_sha256,'e448_source_capacity_sha256':E448_CAPACITY,
                'selection_sha256':a.selection_sha256,'rank_receipt_sha256':a.rank_sha256,
                'rank_arrays_sha256':scores.rank['score_data_sha256'],'support_pins':pins,
                'fit_using_only_original_train':True,'label_and_strata_opened_only_after_blind_scores_verified':True,
                'all_reported_endpoints_of_exact_prespecified_twin_cohort':True,'external_reader_or_clinical_claim':False,
                'paper_split_performance_claim_admitted':False,'native_rows_and_predictions_emitted':False,**result}
        io.fresh_owner(a.output)
        print(io.write_new(a.output/'aggregate.safe.json',io.encode(report)))
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,OverflowError) as err:
        msg=str(err)
        raise SystemExit(msg if msg.startswith('e451-') else 'e451-owner-label-source-or-rank-custody') from None


if __name__=='__main__':
    main()
