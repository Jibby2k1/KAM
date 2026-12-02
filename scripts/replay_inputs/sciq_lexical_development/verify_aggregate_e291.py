"""Verify E291 invariant counts and arithmetic from aggregate safe receipts only."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


PREDICTIONS_SHA='a9b6c8894f61699c389456d919e2fd5aa1aeff568d1f5c782640d24cd45870cd'
OUTCOME_SHA='6627a2428c876e31734e84438a663253e2d6622cabe337d7cf0f7efdc1b2b33b'


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def read_safe(file,digest):
    raw=file.read_bytes()
    need(sha256(raw).hexdigest()==digest,'exact aggregate bytes changed')
    return json.loads(raw)


def near_ratio(number,a,b):
    return isinstance(number,float) and abs(Fraction(number)-Fraction(a,b)) <= Fraction(1,10**12)


def verify(pred,outcome):
    need(outcome['predictions_receipt_sha256']==PREDICTIONS_SHA and pred['role']==outcome['role']=='validation' and
         pred['protocol_sha256']==outcome['protocol_sha256'] and
         pred['native_answer_fields_decoded']==outcome['native_answer_fields_decoded']==
         pred['validation_truth_reads']==outcome['official_test_choice_or_truth_reads']==
         outcome['network_calls']==outcome['cluster_transfers']==outcome['model_calls']==0 and
         outcome['existing_validation_truth_reads']==1,
         'source custody or aggregate linkage disagrees')
    expected={'official_validation':(1000,887),
              'clean_nonempty_support':(887,887)}
    method_cells={}
    for key,(denominator,support) in expected.items():
        panel=outcome['panels'][key]
        need(panel['rows']==panel['components']==pred['panel_rows'][key]==pred['panel_components'][key]==denominator and
             panel['support_present']==support and panel['bootstrap_draws']==4000 and
             panel['uniform_guess_expected_accuracy']==.25,'panel, source support, or resampling scope changed')
        mentioned=panel['literal_slot_multiplicity']
        need(set(mentioned)==set('01234') and sum(x['rows'] for x in mentioned.values())==denominator and
             all(x['rows']==x['official_choice_mentioned']+x['official_choice_not_mentioned']
                 for x in mentioned.values()) and mentioned['0']['official_choice_mentioned']==0,
             'literal category accounting fails')
        if key=='official_validation':
            need({k:r['rows'] for k,r in mentioned.items()}==pred['mention_slot_counts_before_truth'],
                 'non-label literal coverage changed after joining validation key')
        else:
            for cat,row in mentioned.items():
                original=outcome['panels']['official_validation']['literal_slot_multiplicity'][cat]
                need(row['rows']==original['rows']-(113 if cat=='0' else 0),'support-clean subset mention count inconsistent')
        method_cells[key]={}
        for method,stats in panel['methods'].items():
            n=stats['answered']
            k=stats['correct']
            need(0<=k<=n<=denominator and stats['abstained']==denominator-n and
                 near_ratio(stats['coverage'],n,denominator) and near_ratio(stats['complete_accuracy'],k,denominator) and
                 (near_ratio(stats['conditional_accuracy'],k,n) if n else stats['conditional_accuracy'] is None),
                 'reported accuracy or coverage is not the exact count ratio')
            for index,interval in stats['percentile_95'].items():
                pair=interval['interval']
                need(interval['valid_draws']+interval['undefined_draws']==4000 and
                     (pair is None if not interval['valid_draws'] else
                      (len(pair)==2 and 0.<=pair[0]<=pair[1]<=1.)) and
                     (index=='conditional_accuracy' or interval['valid_draws']==4000),
                     'invalid bootstrap draw denominator or percentile range')
            if method=='support_literal_unique':
                need(mentioned['0']['rows']==stats['no_literal_match']==
                     stats['zero_signal'] and stats['multiple_literal_matches']==sum(mentioned[x]['rows'] for x in '234') and
                     n==mentioned['1']['rows'] and k==mentioned['1']['official_choice_mentioned'] and
                     stats['strict_rank_ties'] is None,
                     'literal classifier outcome inconsistent with phrase slots')
            else:
                need(stats['strict_rank_ties']==denominator-n==
                     sum(stats[f'strict_rank_ties_{t}'] for t in (2,3,4)) and
                     stats['zero_signal']<=stats['strict_rank_ties_4'],
                     'rank abstentions do not equal exact ties')
            method_cells[key][method]={'correct':k,'answered':n}
    return {'status':'count_only_replay_verified','prediction_seal_sha256':PREDICTIONS_SHA,
            'outcome_seal_sha256':OUTCOME_SHA,'method_cells':method_cells,
            'verified_native_row_or_answer_file_reads':0}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--prediction-receipt',type=Path,required=True)
    p.add_argument('--aggregate',type=Path,required=True)
    a=p.parse_args()
    result=verify(read_safe(a.prediction_receipt,PREDICTIONS_SHA),read_safe(a.aggregate,OUTCOME_SHA))
    print(json.dumps(result,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
