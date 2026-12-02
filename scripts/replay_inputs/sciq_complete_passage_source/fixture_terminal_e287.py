"""Generated tests for packet identity, reviewer agreement and terminal threshold."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import grade_e287 as grade
import prepare_e287 as stage
import verify_packets_e287 as verify


def reject(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('invalid circumstance accepted')


def roster():
    return [{'pair':stage.key('fixture-pair',i),'donor_component':stage.key('fixture-donor',i),
             'source_code':stage.key('fixture-code',i),'question':f'Generated question {i}?',
             'choices':dict(zip(stage.LETTERS,['red','gold','blue','grey'],strict=True)),
             'source':'A generated genuine clue.','donor':'A generated unrelated clue.'}
             for i in range(stage.ROWS)]


def judgment(n,mode,passed=True):
    genuine=mode=='source'
    return {'number':n,'related':True,'narrows':genuine,'sufficient':genuine,'natural':True,
            'choice':'A' if genuine else '?','leakage':False,'uncertain':not passed}


def main():
    records=roster()
    pairs={r['pair']:r for r in records}
    truth={r['source_code']:'A' for r in records}
    accepted={p['pair'] for p in records[:24]}
    reviews={}
    for r in stage.REVIEWERS:
        packet,mapping=stage.packets(records,r)
        journal=[judgment(m['number'],m['condition'],r=='a' or m['pair'] in accepted) for m in mapping]
        parsed=grade.validate_journal(stage.jsonlines(journal),96)
        reviews[r]=grade.bind_review(packet,mapping,parsed,pairs,r)
        reject(lambda: grade.validate_journal(stage.jsonlines(journal[:-1]+[journal[0]]),96))
        reject(lambda: grade.bind_review(packet[::-1],mapping,parsed,pairs,r))
        wrong=[dict(m) for m in mapping]
        wrong[0]['condition']='source' if wrong[0]['condition']=='donor' else 'donor'
        reject(lambda: grade.bind_review(packet,wrong,parsed,pairs,r))
        wrong=[dict(j) for j in journal]
        wrong[0]['natural']=1
        reject(lambda: grade.validate_journal(stage.jsonlines(wrong),96))
    report=grade.use_joint(pairs,reviews,truth,24)
    assert report['joint_accepted_pairs']==24 and report['status']=='development_semantic_capacity_qualified'
    assert report['gate_contingency_reviewer_a_b']['pair']=={'00':0,'01':0,'10':24,'11':24}
    pair=next(iter(accepted))
    reviews['b'][pair,'donor']['leakage']=True
    under=grade.use_joint(pairs,reviews,truth,24)
    assert under['joint_accepted_pairs']==23 and under['status']=='development_semantic_capacity_stop'
    reject(lambda: grade.consent_scope({'authorized_validation_truth_join':True},stage.key('fake'),{}))
    duplicate=[dict(x) for x in records]
    duplicate[-1]['donor_component']=duplicate[0]['donor_component']
    reject(lambda: stage.require_unique(duplicate))
    with TemporaryDirectory() as scratch:
        dest=Path(scratch)/'generated'
        capacity=stage.key('synthetic-capacity')
        digest=stage.atomic_stage(dest,records,stage.key('all-generated-candidates'),463,capacity)
        result=verify.verify(dest,digest,capacity)
        assert result['validation_truth_reads']==0 and result['presentations_each']==96
        current=dest/'reviewers'/'reviewer-a.jsonl'
        current.write_bytes(current.read_bytes()+b'\n')
        reject(lambda: verify.verify(dest,digest,capacity))
    print(json.dumps({'status':'passed','pairs':48,'review_views_each':96,'exact_gate_pass_at':24,'exact_gate_stop_at':23,
                      'wire_and_condition_mutations_stop':True,'duplicate_donor_or_judgment_stops':True,
                      'owner_local_release_required':True,'native_words_answers_or_scores_read':0},sort_keys=True))


if __name__=='__main__':
    main()
