"""Reduce exact full-publisher OpenBookQA letters and conditional label NLL."""
from argparse import ArgumentParser
from math import exp,fsum,isfinite,log
from pathlib import Path

from transport import record,require,verified


def decide(labels,logits,answer):
    require(len(labels)==len(logits)==4 and set(labels)=={'A','B','C','D'} and answer in labels and
            all(type(x) in (float,int) and isfinite(x) for x in logits),'Invalid four-letter sealed score')
    largest=max(logits)
    pick=next(i for i,x in enumerate(logits) if x==largest)
    nll=log(fsum(exp(x-largest) for x in logits))+(largest-logits[labels.index(answer)])
    require(isfinite(nll),'Conditioned label NLL left the finite scoring domain')
    return labels[pick],nll,sum(x==largest for x in logits)>1


def reduce(prompts,samples,truth,n):
    require(len(prompts)==len(samples)==len(truth)==n,'Missing official released benchmark cases')
    result=[]; per_id={}; official={}
    have=set()
    for p,s,t in zip(prompts,samples,truth):
        require(p['code']==s['code']==t['code'] and p['display_labels']==s['display_labels'] and p['code'] not in have,
                'Complete sealed source order or option label mapping differs')
        have.add(p['code'])
        expected=t['correct_display_label']
        label,nll,tied=decide(p['display_labels'],s['label_logits'],expected)
        require(t['official_id'] not in official,'Repeated official evaluation question')
        official[t['official_id']]=expected
        per_id[t['official_id']]=[label]
        result.append((label==expected,nll,tied))
    # The authors accept all labels offered per question and score 1/k when
    # the reference occurs. Under one submitted letter k is exactly one.
    canonical=fsum(1/len(v) if official[k] in v else 0 for k,v in per_id.items())/n
    right=sum(x[0] for x in result)
    require(right/n==canonical,'Publisher accuracy arithmetic disagreed')
    return {'accuracy':right/n,'correct':right,'questions':n,'mean_four_way_label_nll_nats':fsum(x[1] for x in result)/n,
            'highest_logit_ties':sum(x[2] for x in result),'canonical_single_prediction_accuracy':canonical,
            'conditional_uniform_four_way_nll':log(4)}


def main(a):
    approved=verified(a.source,a.source_sha256)
    require(approved['status']=='full-official-standard-roster-locked' and approved['original_test_denominator']==500,
            'Wrong sealed standard benchmark source')
    split=approved['source_roles']['standard_held']
    pred=verified(a.scores,a.scores_sha256)
    require(pred['source_receipt_sha256']==a.source_sha256 and pred['private_input_sha256']==split['private_input_sha256']
            and pred['study']==approved['study'] and pred['role']=='held',
            'OpenBookQA model outputs do not bind exact full source')
    p=verified(a.source.parent/'held'/'standard-input-private.json',split['private_input_sha256'])
    # Only after the complete prediction row count and exact source order are
    # verified can this scorekeeper open the held official answers.
    n=approved['original_test_denominator']
    require(len(p['rows'])==len(pred['rows'])==n and all(pr['code']==s['code'] and pr['display_labels']==s['display_labels']
            and len(s['label_logits'])==4 and all(type(x) in (int,float) and isfinite(x) for x in s['label_logits'])
            for pr,s in zip(p['rows'],pred['rows'])),
            'Held score roster is incomplete or non-finite')
    t=verified(a.source.parent/'held'/'standard-truth-private.json',split['private_truth_sha256'])
    result=reduce(p['rows'],pred['rows'],t['rows'],n)
    print(record(a.out,{'study':approved['study'],'status':'standard-held-aggregate-complete',
         'source_receipt_sha256':a.source_sha256,'sealed_held_prediction_sha256':a.scores_sha256,
         'test_labels_opened_only_after_complete_seal':True,'idea':'publisher-order single-letter accuracy',
         'per_case_values_written':False,**result}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('source','scores','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('source-sha256','scores-sha256'):
        p.add_argument('--'+k,required=True)
    main(p.parse_args())
