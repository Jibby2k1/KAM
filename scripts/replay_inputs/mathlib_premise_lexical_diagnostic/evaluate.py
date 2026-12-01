"""Open proof-use labels only after blind lexical scores have been committed."""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from math import isfinite
import os
from pathlib import Path

from produce import HERE, PLAN, digest, load, protocol, write


def expected(scores, label):
    own=scores[label]
    strict=sum(x>own for x in scores)
    equal=scores.count(own)
    assert equal>=1
    chance=lambda k: Fraction(min(equal,max(0,k-strict)), equal)
    rr=sum((Fraction(1,k) for k in range(strict+1,strict+equal+1)),Fraction(0))/equal
    return (chance(1),chance(3),rr), equal


def generated_exact_semantics():
    cases=0
    all_perms=list(permutations(range(4)))
    for scores in product(range(3),repeat=4):
        for label in range(4):
            ranks=[]
            for priority in all_perms:
                sequence=sorted(priority,key=lambda x:scores[x],reverse=True)
                ranks.append(sequence.index(label)+1)
            exact=(Fraction(sum(r<=1 for r in ranks),len(ranks)),
                   Fraction(sum(r<=3 for r in ranks),len(ranks)),
                   sum((Fraction(1,r) for r in ranks),Fraction(0))/len(ranks))
            got,_=expected(scores,label)
            assert exact==got
            cases+=1
    chance=Fraction(1,8),Fraction(3,8),sum((Fraction(1,i) for i in range(1,9)),Fraction(0))/8
    for i in range(8):
        ranks=[expected(list(range(8,0,-1)),(i-j)%8)[0] for j in range(8)]
        assert tuple(sum(col,Fraction(0))/8 for col in zip(*ranks,strict=True))==chance
    return cases,chance


def display(v):
    return {'exact_fraction':str(v),'decimal':float(v)}


def summarize(rows, labels, out, work):
    p=protocol()
    seal=work/'blind-score-seal.json'
    locked=load(seal)
    assert locked['protocol_sha256']==PLAN and locked['proof_label_records_read_by_producer']==0
    assert locked['score_generator_sha256']==digest(HERE/'produce.py')
    assert locked['evaluator_sha256']==digest(Path(__file__))
    assert locked['visible_statement_rows_sha256']==p['source_rows_sha256']
    private=work/'private-blind-scores.json'
    assert locked['private_scores_sha256']==digest(private)
    if rows is not None:
        assert digest(rows)==p['source_rows_sha256']
    # Exact toy rank checks use no corpus labels.
    checks, chance=generated_exact_semantics()
    write(work/'proof-label-open-marker.json',{
        'protocol_sha256':PLAN,'blind_score_seal_sha256':digest(seal),'stage':'before-open-proof-use-label-sidecar'
    })
    assert digest(labels)==p['private_label_sidecar_sha256']
    decoded=load(labels)
    truth={v['id']:v for v in decoded}
    records=load(private)
    assert len(truth)==len(decoded)==len(records)==locked['banks']
    assert set(truth)=={r['id'] for r in records}
    methods=('bm25','char_ngram','hash_rotation','fixed_slot')
    reports=defaultdict(list)
    ties=defaultdict(lambda:defaultdict(int))
    counts=defaultdict(int)
    q=p['shapes']['candidate_count']
    for row in records:
        gold=truth[row['id']]
        assert set(row)=={'id','candidate_strings_unique','rotations'} 
        assert gold['proof_use_label_not_applicability']
        namespace=gold['target'].split('.',1)[0]
        assert namespace in p['shapes']['per_file_bank_counts']
        slot=gold['exact_checked_witness_slot']
        assert 0<=slot<q
        assert len(gold['permitted_candidates_in_order'])==q
        assert len(row['rotations'])==q
        for label in ('all','unique'):
            if label=='unique' and not row['candidate_strings_unique']:
                continue
            for group in ('pooled',namespace):
                counts[group,label]+=1
        scores=defaultdict(list)
        for shifts, orders in enumerate(row['rotations']):
            assert set(orders)==set(methods)
            for method in methods:
                values=orders[method]
                assert len(values)==q and all(isfinite(value) for value in values)
                metric,equal=expected(values,(slot-shifts)%q)
                scores[method].append((metric,equal))
        for method, measurements in scores.items():
            metrics,tie_sizes=zip(*measurements,strict=True)
            if method in ('hash_rotation','fixed_slot'):
                average=tuple(sum(values,Fraction(0))/q for values in zip(*metrics,strict=True))
                assert average==chance
            else:
                assert all(pair==metrics[0] for pair in metrics)
                average=metrics[0]
            for group in ('pooled',namespace):
                for label in ('all','unique') if row['candidate_strings_unique'] else ('all',):
                    reports[group,label,method].append(average)
                    ties[group,label][method]+=tie_sizes[0]>1

    assert counts['pooled','all']==19 and counts['pooled','unique']==18
    assert all(counts[family,'all']==n for family,n in p['shapes']['per_file_bank_counts'].items())
    scopes={}
    for group,label in counts:
        bank_count=counts[group,label]
        metrics={}
        for method in methods:
            series=reports[group,label,method]
            assert len(series)==bank_count
            values=tuple(sum(col,Fraction(0))/bank_count for col in zip(*series,strict=True))
            metrics[method]={key:display(value) for key,value in zip(('top1','top3','mrr'),values,strict=True)}
        scopes[f'{group}/{label}']={'banks':bank_count,'metrics':metrics,'banks_with_label_score_ties':dict(ties[group,label])}
    result={
        'protocol':p['protocol'],'protocol_sha256':PLAN,'blind_score_seal_sha256':digest(seal),
        'proof_label_open_marker_sha256':digest(work/'proof-label-open-marker.json'),
        'pinned_transport_aggregate_sha256':p['statement_transport_aggregate_sha256'],
        'private_label_sidecar_sha256':p['private_label_sidecar_sha256'],
        'all_toy_exhaustive_tie_cases_exact':checks,'exact_rotation_chance_validation_cases':8,
        'all_eight_rotations_checked_for_each_bank':19,'source_home_files':2,
        'scope_aggregates':scopes,'expected_uniform_chance':dict(zip(('top1','top3','mrr'),map(display,chance),strict=True)),
        'conditional_two_file_diagnostic_only':True,'independent_generalization_inference_claimed':False,
        'learned_models_fit':0,'row_outputs_or_label_ids_in_public_aggregate':0,
    }
    write(out,result)
    print('Pair labels joined after score seal; exact aggregate metrics complete.')


if __name__=='__main__':
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for a in ('work','labels','out'):
        parser.add_argument('--'+a,type=Path,required=True)
    parser.add_argument('--rows',type=Path)
    args=parser.parse_args()
    summarize(args.rows,args.labels,args.out,args.work)
