"""Join a frozen SciQ lexical stage to the existing validation key and emit counts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from random import Random

import prepare_e291 as stage

DRAWS=4000
SEEDS={stage.PANEL_KEYS[0]:291001,stage.PANEL_KEYS[1]:291002}
PURPOSE='frozen-lexical-scoring-existing-validation-key'
MODES=('coverage','complete_accuracy','conditional_accuracy')


def exact_json(raw):
    def unique(items):
        obj={}
        for key,value in items:
            stage.need(key not in obj,'duplicate JSON key')
            obj[key]=value
        return obj
    return json.loads(raw,object_pairs_hook=unique)


def require_prediction(row):
    support=row['support_present']
    mentions=row['mentions']
    predictions=row['predictions']
    stage.need(type(row['covered']) is bool and type(support) is bool and (not row['covered'] or support) and
               type(mentions) is list and mentions==[label for label in stage.LABELS if label in mentions] and
               (support or not mentions) and set(predictions)==set(stage.METHODS),'bad frozen visibility or mention data')
    for method,cell in predictions.items():
        choice,tie,zero=cell['choice'],cell['top_tie_size'],cell['zero_signal']
        stage.need(set(cell)=={'choice','top_tie_size','zero_signal'} and type(zero) is bool and
                   (choice is None or choice in tuple(stage.LABELS)),'bad lightweight lexical result')
        if method=='support_literal_unique':
            stage.need(tie is None and choice==(mentions[0] if len(mentions)==1 else None) and zero is (not mentions),
                       'literal slot rule violation')
        else:
            stage.need(type(tie) is int and 1<=tie<=4 and (tie==1)==(choice is not None) and (not zero or tie==4),
                       'strict rank rule violation')


def bootstrap(group_cells,seed,draws):
    values=list(group_cells)
    width=2*len(stage.METHODS)+1
    rng=Random(seed)
    output={method:{mode:[] for mode in MODES} for method in stage.METHODS}
    for _ in range(draws):
        indices=Counter(rng.choices(range(len(values)),k=len(values)))
        totals=[0]*width
        for pos,repeats in indices.items():
            for i,value in enumerate(values[pos]):
                totals[i]+=value*repeats
        n=totals[0]
        for i,method in enumerate(stage.METHODS):
            answered,correct=totals[2*i+1:2*i+3]
            bucket=output[method]
            bucket['coverage'].append(answered/n)
            bucket['complete_accuracy'].append(correct/n)
            if answered:
                bucket['conditional_accuracy'].append(correct/answered)
    return {method:{mode:{'interval':percentile95(series),'valid_draws':len(series),'undefined_draws':draws-len(series)}
                    for mode,series in modes.items()} for method,modes in output.items()}


def percentile95(samples):
    if not samples:
        return None
    ordered=sorted(samples)
    def q(level):
        loc=level*(len(ordered)-1)
        a=math.floor(loc)
        b=math.ceil(loc)
        return ordered[a]+(loc-a)*(ordered[b]-ordered[a])
    return [q(0.025),q(.975)]


def grade_panel(panel,truth,seed,draws=DRAWS):
    stage.need(bool(panel),'grade panel empty')
    multiplicity=[Counter(dict.fromkeys(('rows','official_choice_mentioned','official_choice_not_mentioned'),0))
                  for _ in range(5)]
    all_counts={m:Counter(dict.fromkeys(('answered','correct','abstained','strict_rank_ties',
                                       'strict_rank_ties_2','strict_rank_ties_3','strict_rank_ties_4',
                                       'zero_signal','no_literal_match','multiple_literal_matches'),0))
                for m in stage.METHODS}
    groups=defaultdict(lambda:[0]*(2*len(stage.METHODS)+1))
    for row in panel:
        label=truth[row['code']]
        mentioned=row['mentions']
        mc=multiplicity[len(mentioned)]
        mc['rows']+=1
        mc['official_choice_mentioned' if label in mentioned else 'official_choice_not_mentioned']+=1
        group=groups[row['group']]
        group[0]+=1
        for i,method in enumerate(stage.METHODS):
            result=row['predictions'][method]
            choice,tie=result['choice'],result['top_tie_size']
            answered=choice is not None
            correct=choice==label
            group[2*i+1]+=answered
            group[2*i+2]+=correct
            counter=all_counts[method]
            counter['answered']+=answered
            counter['correct']+=correct
            counter['abstained']+=not answered
            counter['zero_signal']+=result['zero_signal']
            if tie is not None and tie>1:
                counter['strict_rank_ties']+=1
                counter[f'strict_rank_ties_{tie}']+=1
            if method=='support_literal_unique':
                counter['no_literal_match']+=not mentioned
                counter['multiple_literal_matches']+=len(mentioned)>1
    intervals=bootstrap([groups[group] for group in sorted(groups)],seed,draws)
    n=len(panel)
    methods={}
    for method,record in all_counts.items():
        answered,correct=record['answered'],record['correct']
        stage.need(0<=correct<=answered<=n and record['abstained']==n-answered and
                   (record['no_literal_match']+record['multiple_literal_matches']==n-answered
                    if method=='support_literal_unique' else record['strict_rank_ties']==n-answered),
                   'answer denominators do not reconcile')
        stats={**record,'coverage':answered/n,'complete_accuracy':correct/n,
               'conditional_accuracy':correct/answered if answered else None,'percentile_95':intervals[method]}
        if method=='support_literal_unique':
            for key in ('strict_rank_ties','strict_rank_ties_2','strict_rank_ties_3','strict_rank_ties_4'):
                stats[key]=None
        else:
            stats['no_literal_match']=stats['multiple_literal_matches']=None
        methods[method]=stats
    masks={str(i):dict(record) for i,record in enumerate(multiplicity)}
    stage.need(sum(x['rows'] for x in masks.values())==n and
               masks['1']['rows']==methods['support_literal_unique']['answered'] and
               masks['1']['official_choice_mentioned']==methods['support_literal_unique']['correct'],
               'literal multiplicity table disagrees with strict unique predictions')
    return {'rows':n,'components':len(groups),'support_present':sum(row['support_present'] for row in panel),
            'methods':methods,'literal_slot_multiplicity':masks,'uniform_guess_expected_accuracy':0.25,
            'bootstrap_seed':seed,'bootstrap_draws':draws}


def check_release(raw,prediction_seal):
    stage.need(exact_json(raw)=={'study':stage.STUDY,'role':'validation','purpose':PURPOSE,
                                'predictions_receipt_sha256':prediction_seal,'existing_validation_key_only':True,
                                'network_or_cluster_transfer':False},
               'an exact local validation key release must bind the frozen predictions')


def main():
    parser=ArgumentParser(description=__doc__)
    for leaf in ('prediction-stage','role-receipt','validation-truth','owner-release','output'):
        parser.add_argument('--'+leaf,type=Path,required=True)
    for leaf in ('predictions-receipt-sha256','owner-release-sha256'):
        parser.add_argument('--'+leaf,required=True)
    a=parser.parse_args()
    stage.source_pins()
    stage.require_owner(a.prediction_stage)
    stage.require_owner(a.output.parent)
    stage.need(not a.output.exists(),'use a fresh score output')
    receipt=exact_json(stage.checked(a.prediction_stage/'receipt-safe.json',a.predictions_receipt_sha256,65536))
    stage.need(receipt['study']==stage.STUDY and receipt['role']=='validation' and
               tuple(receipt['scope_labels'])==stage.PANEL_KEYS and tuple(receipt['methods'])==stage.METHODS and
               receipt['source_census_sha256']==stage.SOURCE_CENSUS and receipt['protocol_sha256']==stage.PROTOCOL and
               receipt['original_role_receipt_sha256']==stage.ROLE_RECEIPT and
               receipt['status']=='validation_predictions_frozen_before_existing_truth_join' and
               all(receipt[key]==0 for key in ('native_answer_fields_decoded','validation_truth_reads',
                                              'test_choice_or_answer_files_opened','model_calls','cluster_transfers','network_calls')),
               'predictions receipt is not validation-only frozen source')
    records_path=a.prediction_stage/'custody'/'predictions.json'
    stage.require_owner(records_path)
    records=exact_json(stage.checked(records_path,receipt['predictions_sha256'],2<<20))
    cfg=stage.lock()
    stage.need(len(records)==stage.N and all(row['code']==stage.pin(stage.pack([cfg['study'],'validation',i]))
                                           for i,row in enumerate(records)),'original validation ordering changed')
    for row in records:
        require_prediction(row)
    panel={stage.PANEL_KEYS[0]:records,stage.PANEL_KEYS[1]:[r for r in records if r['covered']]}
    stage.need({p:len(records) for p,records in panel.items()}==receipt['panel_rows'] and
               {p:len({r['group'] for r in records}) for p,records in panel.items()}==receipt['panel_components'] and
               dict(Counter(str(len(r['mentions'])) for r in records))==receipt['mention_slot_counts_before_truth'] and
               sum(r['support_present'] for r in records)==receipt['official_support_nonempty'],
               'pretruth scope or counts no longer replay')
    role=exact_json(stage.checked(a.role_receipt,stage.ROLE_RECEIPT,65536))
    stage.need(role['status']=='local_author_roles_sealed' and role['source_lock_sha256']==stage.LOCK_SHA and
               role['first_label_free_source_sha256']==stage.SOURCE_CENSUS and a.validation_truth.name=='standard-labels.json' and
               a.validation_truth.parent.name=='scorer' and a.validation_truth.parent.parent.name=='validation',
               'only the exact existing validation scorer can enter')
    stage.require_owner(a.owner_release)
    check_release(stage.checked(a.owner_release,a.owner_release_sha256,4096),a.predictions_receipt_sha256)
    stage.require_owner(a.validation_truth)
    # The only sealed answer read follows exact prediction and authorization checks.
    gold=exact_json(stage.checked(a.validation_truth,role['role_seals']['validation']['truth_sha256'],1<<20))
    stage.need(len(gold)==len(records) and all(set(answer)=={'code','correct_label'} and
               answer['code']==row['code'] and answer['correct_label'] in tuple(stage.LABELS)
               for answer,row in zip(gold,records,strict=True)),'exact original answer join changed')
    truth={r['code']:r['correct_label'] for r in gold}
    stage.need(Counter(truth.values())==Counter(dict.fromkeys(stage.LABELS,250)),'original exact balanced key altered')
    result={'study':stage.STUDY,'status':'validation_lexical_controls_complete','role':'validation','panels':{},
            'predictions_receipt_sha256':a.predictions_receipt_sha256,'role_receipt_sha256':stage.ROLE_RECEIPT,
            'protocol_sha256':stage.PROTOCOL,'bootstrap_percentile_levels':[0.025,0.975],
            'existing_validation_truth_reads':1,'native_answer_fields_decoded':0,'official_test_choice_or_truth_reads':0,
            'network_calls':0,'cluster_transfers':0,'model_calls':0}
    for name,rows in panel.items():
        result['panels'][name]=grade_panel(rows,truth,SEEDS[name])
    digest=stage.write(a.output,stage.pack(result))
    print(stage.pack({'status':result['status'],'aggregate_sha256':digest}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(stage.pack({'status':'E291-grade-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
