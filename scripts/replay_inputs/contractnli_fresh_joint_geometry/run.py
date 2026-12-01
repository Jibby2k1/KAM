"""Check jointly qualified, unused training-source witnesses and contextual donors."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

from tokenizers import Tokenizer


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(repo, private, output):
    project=Path(__file__).resolve().parent
    lock=json.loads((project/'lock.json').read_bytes())
    archived=repo/'scripts/replay_inputs'
    donor=private/'contractnli_donor_screen_census'
    old_stage=private/'contractnli_semantic_pilot'
    source=private/'contractnli_source'
    context=archived/'contractnli_matched_context_census/qualify_context.py'
    paths={'run':Path(__file__), 'protocol':project/'protocol.json','donor_source':donor/'census.py',
           'donor_plan':donor/'plan.json','context':context,'old_preparer':old_stage/'prepare.py'}
    assert {k:digest(p) for k,p in paths.items()}==lock['sha256']
    d=runpy.run_path(str(paths['donor_source']))
    ctx=runpy.run_path(str(context))
    dp=json.loads(d['read_pin'](paths['donor_plan'], d['PLAN_SHA']))
    old=d['load_preparer'](dp)
    plan=json.loads(d['read_pin'](old_stage/'plan.json',dp['previous_geometry_plan_sha256']))
    original_lock=json.loads(d['read_pin'](source/'lock.json',plan['prior_source_geometry_lock_sha256']))
    bounded_lock=json.loads(d['read_pin'](source/'bounded-lock.json',plan['prior_bounded_geometry_lock_sha256']))
    d['read_pin'](source/'survey.py',original_lock['source_code_sha256'])
    d['read_pin'](source/'bounded_donors.py',bounded_lock['sources']['source'])
    corpus=json.loads(d['read_pin'](old.TRAIN,dp['training_member_sha256']))
    d['read_pin'](old.TOKENIZER,dp['tokenizer_sha256'])
    sys.path.insert(0,str(source))
    import survey
    import bounded_donors as bounded
    codec=Tokenizer.from_file(str(old.TOKENIZER))
    risks=d['screen'](dp)
    priority=old.priorities(plan)
    candidates,_,_=old.inventory(corpus,codec,survey,bounded,plan,priority)
    matched,_=old.selected_sample(candidates,4,priority)
    assert matched is not None
    prior_ids={candidate.family for pair in matched for candidate in pair}
    assert len(prior_ids)==8
    unused=[row for row in candidates if row.family not in prior_ids]
    assert len(unused)==667
    _,_,_,donors=d['census'](corpus,codec,old,survey,bounded,unused,priority,risks)
    scope=donors['screened_flexible_padding']
    assert len(scope)==555
    ctx['unit_results'].__globals__['order']=lambda total: [(total//2,total//2)]
    stages={}
    for t in (8,16):
        pad=(t//2,t//2)
        accepted=[]
        exits=Counter()
        for raw in scope:
            row=raw
            doc=corpus['documents'][row.document]
            errors, check=ctx['unit_results'](doc,row,codec,survey,t)[pad]
            if check is None:
                exits['no_valid_symmetric_projection']+=1
                continue
            if not check['retains_at_least_32_token_witness_donor_gap']:
                exits['exits_gap_after_expansion']+=1
                continue
            if check['new_neighboring_official_spans_reached_by_witness_expansion']:
                exits['new_witness_annotation_contact']+=1
                continue
            text=doc['text']
            starts,stops=zip(*codec.encode(text,add_special_tokens=False).offsets,strict=True)
            projections=[ctx['project'](text,starts,stops,span,pad,row.width+t,codec,survey)[0] for span in row.donors]
            assert all(val is not None for val in projections)
            if any(risks(text[donor.chars[0]:donor.chars[1]]) for donor in projections):
                exits['literal_marker_in_actual_expanded_donor']+=1
                continue
            accepted.append(row)
        assert sum(exits.values())+len(accepted)==len(scope)
        stages[t]={'rows':len(accepted),'first_exits':dict(exits),'matched_capacity':d['balanced_capacity'](accepted,old,priority),
                   'retained_rows_by_label':dict(Counter(v.direction for v in accepted))}
    receipt={'protocol':lock['protocol'],'lock_sha256':digest(project/'lock.json'),'train_only':True,
             'old_pilot_family_count_excluded':8,'screened_candidate_fixed_pair_rows':len(scope),'stages':stages,
             'review_packets_outcomes_or_heldout_members_read':False,'reported_source_geometry_only':True}
    with output.open('x',encoding='utf-8') as f:
        json.dump(receipt,f,indent=2,sort_keys=True)
        f.write('\n')
    print(json.dumps(receipt,sort_keys=True))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('repo','private','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.repo,args.private,args.output)
