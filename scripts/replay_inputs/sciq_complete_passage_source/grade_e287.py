"""Grade two complete, sealed local E287 blind reviews and emit counts only."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import prepare_e287 as stage


FLAGS=('related','narrows','sufficient','natural','leakage','uncertain')
FIELDS=(*FLAGS,'choice')
PROTOCOL_VERSION='e287-owner-local-terminal-v1'


def is_hex(value):
    return type(value) is str and len(value)==64 and all(x in '0123456789abcdef' for x in value)


def private(path):
    stage.need(path.stat().st_mode&0o077==0 and not path.is_symlink(),'expected owner-only nonsymlink custody')


def unique_object(entries):
    result={}
    for key,value in entries:
        stage.need(key not in result,'repeated JSON key')
        result[key]=value
    return result


def lines(raw):
    return [json.loads(line,object_pairs_hook=unique_object) for line in raw.splitlines()]


def validate_journal(raw, expected):
    rows=lines(raw)
    stage.need(len(rows)==expected,'review count differs from the complete packet')
    result={}
    for row in rows:
        stage.need(type(row) is dict and set(row)=={'number',*FIELDS} and type(row['number']) is int and
                   1<=row['number']<=expected and row['number'] not in result and
                   all(type(row[k]) is bool for k in FLAGS) and row['choice'] in (*stage.LETTERS,'?'),
                   'malformed, repeated or unregistered judgment')
        result[row['number']]=row
    return result


def expected_blind_row(pair, condition, number):
    return {'number':number,'question':pair['question'],'choices':pair['choices'],'passage':pair[condition]}


def expected_order(pairs, reviewer):
    return [(rank[1],rank[2]) for rank in sorted((stage.key('reviewer-order-'+reviewer,p,b),p,b)
                                                for p in pairs for b in stage.MODES)]


def bind_review(packet,mapping,journal,pairs,reviewer):
    expected=expected_order(pairs,reviewer)
    stage.need(len(packet)==len(mapping)==len(journal)==len(expected),'incomplete packet, map or journal')
    correctly_joined={}
    for i,(visible,hidden,(pair_id,condition)) in enumerate(zip(packet,mapping,expected,strict=True),1):
        pair=pairs[pair_id]
        stage.need(expected_blind_row(pair,condition,i)==visible and hidden==
                   {'number':i,'pair':pair_id,'condition':condition,'source_code':pair['source_code'],
                    'presentation_sha256':stage.pin(stage.pack(visible))},
                   'blind presentation or independently replayed mapping changed')
        correctly_joined[pair_id,condition]={k:journal[i][k] for k in FIELDS}
    return correctly_joined


def consent_scope(release, stage_sha, journal_pins):
    stage.need(release=={'study':stage.STUDY,'stage_sha256':stage_sha,'purpose':PROTOCOL_VERSION,
                         'authorized_validation_truth_join':True,'judgment_sha256':journal_pins,
                         'role':'validation','declared_independent_reviewers':True},
               'exact post-review validation truth join authorization absent')


def validate_truth(raw,codes):
    rows=json.loads(raw)
    stage.need(type(rows) is list and len(rows)==1000,'exact original validation key denominator changed')
    truth={}
    for row in rows:
        stage.need(set(row)=={'code','correct_label'} and is_hex(row['code']) and row['code'] not in truth and
                   row['correct_label'] in stage.LETTERS,'original validation key is malformed')
        truth[row['code']]=row['correct_label']
    stage.need(set(codes)<=truth.keys(),'selected option code not in original validation truth')
    return truth


def cue_qualifies(result, true_choice):
    return (result['related'] and result['narrows'] and result['sufficient'] and result['natural'] and
            not result['leakage'] and not result['uncertain'] and result['choice']==true_choice)


def donor_qualifies(result):
    return (result['related'] and not result['narrows'] and not result['sufficient'] and result['natural'] and
            not result['leakage'] and not result['uncertain'] and result['choice']=='?')


def use_joint(pairs,reviews,truth,threshold):
    keys={(pair,mode) for pair in pairs for mode in stage.MODES}
    stage.need(set(reviews)==set(stage.REVIEWERS) and all(set(r)==keys for r in reviews.values()),
               'terminal score coverage differs from locked paired presentations')
    by_reviewer={r:Counter() for r in stage.REVIEWERS}
    agreement={mode:Counter() for mode in stage.MODES}
    flags={mode:{flag:Counter() for flag in FLAGS} for mode in stage.MODES}
    joint={mode:Counter(dict.fromkeys(('00','01','10','11'),0)) for mode in (*stage.MODES,'pair')}
    for pair,p in pairs.items():
        label=truth[p['source_code']]
        passes={}
        for reviewer,verdicts in reviews.items():
            cue=cue_qualifies(verdicts[pair,'source'],label)
            donor=donor_qualifies(verdicts[pair,'donor'])
            passes[reviewer]={'source':cue,'donor':donor,'pair':cue and donor}
            by_reviewer[reviewer].update({key:int(ok) for key,ok in passes[reviewer].items()})
        for mode in stage.MODES:
            a,b=[reviews[r][pair,mode] for r in stage.REVIEWERS]
            agreement[mode].update({f:int(a[f]==b[f]) for f in FIELDS})
            agreement[mode]['exact_all_fields']+=a==b
            for f in FLAGS:
                flags[mode][f][f'{int(a[f])}{int(b[f])}']+=1
        for mode in joint:
            a,b=(passes[r][mode] for r in stage.REVIEWERS)
            joint[mode][f'{int(a)}{int(b)}']+=1
    passing=joint['pair']['11']
    stage.need(all(sum(v.values())==len(pairs) for v in joint.values()),'paired contingency arithmetic changed')
    return {'role':'validation','pairs':len(pairs),'joint_accepted_pairs':passing,'joint_acceptance_floor':threshold,
            'status':'development_semantic_capacity_qualified' if passing>=threshold else 'development_semantic_capacity_stop',
            'accepted_counts_by_reviewer':by_reviewer,'gate_contingency_reviewer_a_b':joint,
            'field_agreement_counts':agreement,'boolean_contingency_by_condition_and_field':flags}


def main():
    p=ArgumentParser(description=__doc__)
    for field in ('packet-stage','release','role-receipt','validation-truth','output','review-a','review-b'):
        p.add_argument('--'+field,type=Path,required=True)
    for field in ('packet-stage-sha256','capacity-sha256','release-sha256','review-a-sha256','review-b-sha256'):
        p.add_argument('--'+field,required=True)
    a=p.parse_args()
    stage.source_pins()
    stage.need(not a.output.exists(),'terminal report is once-only at its declared destination')
    private(a.output.parent)
    directory=a.packet_stage
    private(directory)
    receipt=json.loads(stage.checked(directory/'receipt-safe.json',a.packet_stage_sha256,65536))
    stage.need(receipt['study']==stage.STUDY and receipt['status']=='blinded_development_review_ready' and
               receipt['role']=='validation' and receipt['source_capacity_sha256']==a.capacity_sha256 and
               receipt['e270_role_receipt_sha256']==stage.ROLE_RECEIPT and receipt['protocol_sha256']==stage.PROTOCOL and
               receipt['rubric_sha256']==stage.RUBRIC and receipt['selected_pairs']==receipt['selected_unique_donors']==stage.ROWS and
               receipt['joint_acceptance_floor']==stage.FLOOR and receipt['source_candidates']>=stage.ROWS and
               all(receipt[k]==0 for k in ('new_native_answer_reads','test_option_or_answer_reads','validation_truth_file_reads',
                                          'model_calls','network_requests','cluster_transfers')),
               'independent review stage receipts no longer match the committed validation lane')
    private(directory/'custody'/'pairs.json')
    roster=json.loads(stage.checked(directory/'custody'/'pairs.json',receipt['selected_pairs_sha256'],1<<20))
    stage.require_unique(roster)
    stage.need(len(roster)==stage.ROWS and
               all(is_hex(row[k]) for row in roster for k in ('pair','source_code','donor_component')),
               'review pair coverage or identifier format changed')
    pairs={row['pair']:row for row in roster}
    reviews={}
    journal_pins={}
    for r in stage.REVIEWERS:
        current=receipt['reviewers'][r]
        packet=directory/'reviewers'/f'reviewer-{r}.jsonl'
        mapping=directory/'custody'/f'map-{r}.jsonl'
        journal=getattr(a,'review_'+r)
        for file in (packet,mapping,journal):
            private(file)
        journal_pins[r]=getattr(a,'review_'+r+'_sha256')
        stage.need(current['presentations']==2*stage.ROWS,'review denominator changed')
        reviews[r]=bind_review(lines(stage.checked(packet,current['packet_sha256'],1<<20)),
                               lines(stage.checked(mapping,current['condition_map_sha256'],1<<20)),
                               validate_journal(stage.checked(journal,journal_pins[r],1<<20),2*stage.ROWS),
                               pairs,r)
    role=json.loads(stage.checked(a.role_receipt,stage.ROLE_RECEIPT,65536))
    stage.need(a.validation_truth.name=='standard-labels.json' and a.validation_truth.parent.name=='scorer' and
               a.validation_truth.parent.parent.name=='validation' and role['source_lock_sha256']==stage.LOCK_SHA,
               'only the existing named validation truth can be joined')
    private(a.release)
    release=json.loads(stage.checked(a.release,a.release_sha256,4096))
    consent_scope(release,a.packet_stage_sha256,journal_pins)
    private(a.validation_truth)
    # One scoped truth read after authenticating both files, roles and the custodian release.
    truth=validate_truth(stage.checked(a.validation_truth,role['role_seals']['validation']['truth_sha256'],1<<20),
                         [p['source_code'] for p in roster])
    report=use_joint(pairs,reviews,truth,stage.FLOOR)
    report.update({'study':stage.STUDY,'packet_stage_sha256':a.packet_stage_sha256,
                   'e270_role_receipt_sha256':stage.ROLE_RECEIPT,
                   'rubric_sha256':stage.RUBRIC,'judgment_sha256':journal_pins, 'release_sha256':a.release_sha256,
                   'both_blind_packet_mappings_verified':True,'existing_validation_truth_role_reads':1,
                   'new_native_answer_reads':0,'test_responses_or_truth_reads':0,'model_calls':0,'cluster_transfers':0})
    digest=stage.write(a.output,stage.pack(report))
    print(stage.pack({'status':report['status'],'accepted_pairs':report['joint_accepted_pairs'],
                      'decision_sha256':digest}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(stage.pack({'status':'E287-terminal-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
