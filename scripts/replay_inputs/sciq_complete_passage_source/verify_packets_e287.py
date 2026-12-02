"""Independently verify both development packet orders, mappings and wire boundaries without outcomes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import grade_e287 as grade
import prepare_e287 as stage


def verify(root,digest,capacity_sha256):
    stage.source_pins()
    grade.private(root)
    safe=json.loads(stage.checked(root/'receipt-safe.json',digest,65536))
    stage.need(safe['role']=='validation' and safe['study']==stage.STUDY and
               safe['selected_pairs']==safe['selected_unique_donors']==stage.ROWS and
               safe['status']=='blinded_development_review_ready' and
               safe['source_capacity_sha256']==capacity_sha256,
               'semantic release is not the E287 validation-only packet')
    roster=root/'custody'/'pairs.json'
    grade.private(roster)
    records=json.loads(stage.checked(roster,safe['selected_pairs_sha256'],1<<20))
    stage.require_unique(records)
    stage.need(len(records)==stage.ROWS and all(grade.is_hex(row[item]) for row in records
                                               for item in ('pair','source_code','donor_component')),
               'pair roster malformed')
    pairs={row['pair']:row for row in records}
    orders={}
    all_visible={}
    for r in stage.REVIEWERS:
        p=root/'reviewers'/f'reviewer-{r}.jsonl'
        m=root/'custody'/f'map-{r}.jsonl'
        grade.private(p)
        grade.private(m)
        receipt=safe['reviewers'][r]
        visible=grade.lines(stage.checked(p,receipt['packet_sha256'],1<<20))
        hidden=grade.lines(stage.checked(m,receipt['condition_map_sha256'],1<<20))
        order=grade.expected_order(pairs,r)
        stage.need(len(order)==len(visible)==len(hidden)==receipt['presentations']==2*stage.ROWS,
                   'review count diverged')
        joined={}
        for number,(wire,private,(pair,mode)) in enumerate(zip(visible,hidden,order,strict=True),1):
            row=pairs[pair]
            expected=grade.expected_blind_row(row,mode,number)
            stage.need(wire==expected and private=={'number':number,'pair':pair,'condition':mode,
                                                    'source_code':row['source_code'],
                                                    'presentation_sha256':stage.pin(stage.pack(expected))},
                       'reader content or private condition scope fails separate replay')
            payload=dict(wire)
            del payload['number']
            joined[pair,mode]=payload
        orders[r]=order
        all_visible[r]=joined
    stage.need(orders['a']!=orders['b'] and all_visible['a']==all_visible['b'],
               'reviewer packets are not two shuffles of the same blind contents')
    return {'study':stage.STUDY,'status':'both_blind_packets_verified','role':'validation',
            'packet_stage_sha256':digest,'distinct_target_components':stage.ROWS,
            'distinct_training_donor_components':stage.ROWS,
            'presentations_each':2*stage.ROWS,'visible_contents_exact_across_reviewer_shuffles':True,
            'validation_truth_reads':0,'test_options_or_truth_reads':0,'model_calls':0}


def main():
    run=ArgumentParser(description=__doc__)
    run.add_argument('--packet-stage',required=True,type=Path)
    run.add_argument('--packet-stage-sha256',required=True)
    run.add_argument('--output',required=True,type=Path)
    run.add_argument('--capacity-sha256',required=True)
    a=run.parse_args()
    grade.private(a.output.parent)
    report=verify(a.packet_stage,a.packet_stage_sha256,a.capacity_sha256)
    print(stage.pack({'status':report['status'],'sha256':stage.write(a.output,stage.pack(report))}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(stage.pack({'status':'E287-packet-verification-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
