"""Owner-only match of frozen E309 development rankings and exact source labels."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from datetime import timedelta
from math import comb
from pathlib import Path

import prepare_e309 as p
import rank_e309 as r


def ci(success,n,alpha=.05):
    if n==0:
        return None
    def solve(upper):
        a,b=0.,1.
        direction=range(success+1) if upper else range(success,n+1)
        for _ in range(56):
            m=(a+b)/2
            tail=sum(comb(n,i)*m**i*(1-m)**(n-i) for i in direction)
            if (tail>alpha/2)==upper:
                a=m
            else:
                b=m
        return (a+b)/2
    return [0. if success==0 else solve(False),1. if success==n else solve(True)]


def describe(n,hit):
    return {'rows':n,'hits':hit,'fraction':hit/n if n else None,'exact_binomial_95':ci(hit,n)}


def compare(a,b):
    p.need(a.keys()==b.keys() and all(type(x) is bool for row in (a,b) for x in row.values()),'different paired scope')
    n10=sum(a[i] and not b[i] for i in a)
    n01=sum(b[i] and not a[i] for i in a)
    d=n01+n10
    value=min(1.,2*sum(comb(d,j) for j in range(min(n01,n10)+1))/(2**d)) if d else None
    return {'families':len(a),'a_only':n10,'b_only':n01,'discordances':d,'two_sided_exact_sign_p':value}


def summary(vectors,groups):
    """
    Each vector row carries query-scoped booleans. The set of rows for a family has
    exactly two entries. Returned summaries expose only metrics and counts.
    """
    output={}
    byfamily={}
    for kind,cases in groups.items():
        endpoints=[v for pair in cases.values() for v in pair]
        names=set(next(iter(vectors.values())))
        stats={}
        for method in sorted(names):
            cell=[vectors[q][method] for q in endpoints]
            pairs={c:all(vectors[q][method]['correct'] for q in qs) for c,qs in cases.items()}
            both_answer=sum(all(vectors[q][method]['answered'] for q in qs) for qs in cases.values())
            n=len(cell)
            correct=sum(v['correct'] for v in cell)
            answered=sum(v['answered'] for v in cell)
            dims={'pair_strict':describe(len(pairs),sum(pairs.values())),
                  'endpoint_exact':describe(n,correct),'endpoint_coverage':describe(n,answered),
                  'endpoint_conditional_correct':describe(answered,correct),
                  'pairs_with_both_outputs_present':both_answer,'wrong_answered_endpoints':answered-correct,
                  'abstention_count':n-answered}
            if 'answer_present' in cell[0]:
                for field in ('answer_present','certificate_visible'):
                    dims[field+'_pair']=describe(len(cases),sum(all(vectors[q][method][field] for q in ids)
                                                                 for ids in cases.values()))
                    dims[field+'_endpoint']=describe(n,sum(v[field] for v in cell))
                for field in ('wrong_family_rows','same_raw_wrong_family_rows','near_cutoff_rows','same_package_later_higher_present'):
                    dims[field]=sum(v[field] for v in cell)
            if 'reason' in cell[0]:
                dims['endpoint_reasons']=dict(Counter(v['reason'] for v in cell))
                dims['interval_overlap_abstentions']=sum(v.get('interval_overlap',False) for v in cell)
                dims['overlapping_interval_competitor_rows']=sum(v.get('interval_overlap_competitors',0) for v in cell)
                dims['exact_point_tie_competitor_rows']=sum(v.get('exact_tie_competitors',0) for v in cell)
                dims['strictly_later_uncertain_competitor_rows']=sum(v.get('later_uncertain_competitors',0) for v in cell)
                dims['literal_version_coincidences_wrong_package']=sum(v['version_only'] and not v['correct'] for v in cell)
            stats[method]=dims
            byfamily[kind,method]=pairs
        output[kind]=stats
    return output,byfamily


def qualified_scope(queries,staged,rows):
    joined={item['query_id']:item for item in staged}
    groups={k:defaultdict(list) for k in p.CLASSES}
    p.need(len(joined)==len(staged)==len(queries)==p.QUERIES,'restricted truth denominator changed')
    for q in queries:
        item=joined[q['query_id']]
        package=q['package']
        target=rows[item['expected_row_id']]
        current=rows[p.key(p.DISCRIMINATOR,package,item['current_version'])]
        cut=r.timestamp(q['cutoff'])
        expected_higher=sorted(x.ref for x in rows.values() if x.package==package and x.rank>target.rank)
        p.need(set(item)=={'query_id','case_id','class','expected_version','expected_row_id','required_higher_row_ids',
                           'has_later_higher_hard_negative','current_version'} and
               item['case_id']==q['case_id'] and item['class'] in groups and target.package==current.package==package and
               target.version==item['expected_version'] and item['required_higher_row_ids']==expected_higher and
               r.independent([x for x in rows.values() if x.package==package],cut)['predicted_row_id']==target.ref and
               item['has_later_higher_hard_negative'] is any(rows[k].lower>cut for k in expected_higher),
               'restricted native truth, independent typed oracle or higher-rank certificate changed')
        groups[item['class']][q['case_id']].append(q['query_id'])
    p.need([len(groups[k]) for k in p.CLASSES]==[12,9] and
           len({c for section in groups.values() for c in section})==p.CASES,'development class role certificate counts changed')
    for kind,cases in groups.items():
        for ids in cases.values():
            left,right=(joined[s] for s in ids)
            p.need(len(ids)==2 and ((left['expected_version']!=right['expected_version'])==(kind==p.CLASSES[0])) and
                   (kind!=p.CLASSES[1] or all(t['has_later_higher_hard_negative'] for t in (left,right))),
                   'frozen pair-change or positive later stable scope changed')
    groups['all_development']={case_id:ids for kind in p.CLASSES for case_id,ids in groups[kind].items()}
    return joined,groups


def mark(prediction,label,rec):
    out=prediction['predicted_row_id']
    return {'correct':out==label['expected_row_id'],'answered':out is not None,
            'version_only':out is not None and rec[out].version==label['expected_version'],
            **{field:v for field,v in prediction.items() if field!='predicted_row_id'}}


def grade(reader,committed,truth):
    bank,qs=r.safe_reader(reader)
    byid={x.ref:x for x in bank}
    labels,groups=qualified_scope(qs,truth,byid)
    full={}
    topk={}
    for q,out in zip(qs,committed,strict=True):
        x=q['query_id']
        p.need(out['query_id']==x,'envelope or row alignment changed')
        true=labels[x]
        cutoff=r.timestamp(q['cutoff'])
        proper={method:mark(row,true,byid) for method,row in out['full'].items()}
        current=r.verdict(byid[p.key(p.DISCRIMINATOR,q['package'],true['current_version'])],'scorer_only_current_version_guess')
        proper['scorer_only_current_version_guess']=mark(current,true,byid)
        truth_rank=byid[true['expected_row_id']].rank
        higher=set(true['required_higher_row_ids'])
        candidates={}
        for method,items in out['retrieval'].items():
            for k in r.BUDGETS:
                truncated=items['ranked_top16'][:k]
                p.need(len(truncated)==len(set(truncated))==k,'physical candidate budget changed')
                cell=mark(items['typed_outputs'][str(k)],true,byid)
                p.need(not cell['answered'] or items['typed_outputs'][str(k)]['predicted_row_id'] in truncated,
                       'truncated reader returned an undisplayed candidate')
                shown={y:byid[y] for y in truncated}
                observed=true['expected_row_id'] in shown
                wrong=[y for y in shown.values() if y.package!=q['package']]
                candidates[f'{method}_k{k}']={'correct':cell['correct'],'answered':cell['answered'],
                    'answer_present':observed,'certificate_visible':observed and higher<=shown.keys(),
                    'wrong_family_rows':len(wrong),
                    'same_raw_wrong_family_rows':sum(y.version==true['expected_version'] for y in wrong),
                    'near_cutoff_rows':sum(y.lower<=cutoff+timedelta(days=7) and y.upper>=cutoff-timedelta(days=7)
                                           for y in shown.values()),
                    'same_package_later_higher_present':any(y.package==q['package'] and y.rank>truth_rank and y.lower>cutoff
                                                            for y in shown.values())}
        full[x]=proper
        topk[x]=candidates
    complete,complete_pairs=summary(full,groups)
    capacity,retrieval_pairs=summary(topk,groups)
    all_=complete['all_development']
    exact=all(all_[m]['endpoint_exact']['hits']==p.QUERIES for m in ('typed_numeric','typed_independent'))
    changed=p.CLASSES[0]
    stable=p.CLASSES[1]
    bm25='bm25_literal_k8'
    name='package_name_hash_k8'
    pair_recall={k:capacity[k][bm25]['answer_present_pair']['hits'] for k in p.CLASSES}
    usable=exact and pair_recall[changed]>=8 and pair_recall[stable]>=6
    eligible=[capacity['all_development'][m] for m in (name,bm25)]
    ceiling=all(a['answer_present_pair']['hits']==a['pair_strict']['hits']==p.CASES for a in eligible)
    comparisons={}
    for k in groups:
        comparisons[k]={'typed_numeric_vs_typed_latest_time':compare(complete_pairs[k,'typed_numeric'],
                                                                    complete_pairs[k,'typed_latest_time']),
                        'BM25_vs_literal_package_hash_k8':compare(retrieval_pairs[k,bm25],retrieval_pairs[k,name])}
    return {'complete_bank_outcomes':complete,'fixed_physical_budget_retrieval':capacity,'paired_discordance':comparisons,
            'registered_decision':{'independent_full_typed_exact_42_all':exact,'BM25_k8_pair_answer_presence':pair_recall,
                                   'k8_changed_floor':8,'k8_controlled_stable_floor':6,'development_text_gate_passed':usable,
                                   'BM25_and_name_hash_candidate_and_answer_ceiling':ceiling},
            'reader_corpus_role_counts':{'development_rows':len(bank),'held_rows':0,'development_pairs':p.CASES,
                                         'development_endpoint_queries':p.QUERIES},
            'full_bank_row_references_per_arm':len(bank)*len(qs),
            'topk_logical_row_references_per_arm':{str(k):k*len(qs) for k in r.BUDGETS}}


def main():
    parser=ArgumentParser(description=__doc__)
    for field in ('source','ranks','output'):
        parser.add_argument('--'+field,type=Path,required=True)
    for field in ('source-sha256','ranks-sha256'):
        parser.add_argument('--'+field,required=True)
    a=parser.parse_args()
    p.pins()
    p.private(a.output.parent)
    p.need(not a.output.exists(),'fresh development-only grade needed')
    source=p.read(a.source/'source-safe.json',a.source_sha256)
    ranking=p.read(a.ranks/'ranking-safe.json',a.ranks_sha256)
    p.need(source['study']==ranking['study']==p.STUDY and source['role']==ranking['role']=='development' and
           source['status']=='development_native_roles_sealed' and source['held_event_payloads_or_labels_decoded']==0 and
           ranking['status']=='candidate_rankings_frozen_before_truth_join' and ranking['held_or_scorer_role_file_reads']==0 and
           ranking['source_receipt_sha256']==a.source_sha256 and ranking['reader_wire_sha256']==source['reader_sha256'] and
           tuple(ranking['retrieval_arms'])==r.METHODS and tuple(ranking['full_arms'])==r.FULL and
           tuple(ranking['exact_physical_budgets'])==r.BUDGETS and ranking['primary_budget']==r.PRIMARY,
           'ranking and source commitments disagree')
    reader=p.read(a.source/'reader'/'roles.json',source['reader_sha256'])
    result=p.read(a.ranks/'rankings-private.json',ranking['rank_commit_sha256'])
    p.need(result['study']==p.STUDY and result['role']=='development' and r.run_reader(reader)==result['predictions'],
           'frozen no-label rank receipt fails independent execution replay')
    # One owner-local development truth read follows authentication of every reader/ranking byte.
    scorer=p.read(a.source/'scorer'/'truth.json',source['scorer_sha256'])
    p.need(scorer['study']==p.STUDY and scorer['role']=='development','owner-local development truth only')
    metrics=grade(reader,result['predictions'],scorer['labels'])
    final={'study':p.STUDY,'role':'development','status':'development_retained_baselines_complete',
           'source_receipt_sha256':a.source_sha256,'ranking_receipt_sha256':a.ranks_sha256,
           'development_scorer_role_reads':1,'held_reader_or_scorer_roles_released':0,
           'model_or_gpu_calls':0,'hpg_transfers':0,'native_rows_or_ids_in_aggregate':0,**metrics}
    pin=p.save(a.output,final)
    print(p.pack({'status':final['status'],'safe_sha256':pin,'registered_decision':metrics['registered_decision']}).decode(),end='')


if __name__=='__main__':
    main()
