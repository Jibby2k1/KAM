"""Owner-local natural sentence evidence geometry. Reads anonymous options only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import geometry_e264 as geometry
from geometry_precheck import equal_geometry
from source_audit_e270 import canon, cli, qualify, reservation_keys, sentences, source_rows
from transport_e270 import LOCK_SHA, checked, lock, need, pack, pin, verify_receipt, write


LABELS=('A','B','C','D')


@dataclass(frozen=True)
class Donor:
    component: int
    text: str
    words: frozenset


def source_donors(data, groups, roles, blocked_groups, blocked_facts, settings):
    lo,hi=settings['minimum_sentence_words'],settings['maximum_sentence_words']
    nontraining={canon(x) for role in ('validation','test') for raw in data[role] for x in sentences(raw['support'],lo,hi)}
    unique=defaultdict(dict)
    homes=defaultdict(set)
    counts=Counter()
    for i,row in enumerate(data['train']):
        component=groups['train',i]
        for sentence in sentences(row['support'],lo,hi):
            key=canon(sentence)
            homes[key].add(component)
            if component not in roles['train'] or component in blocked_groups:
                counts['reserved_component_sentence_rows']+=1
            elif key in nontraining or pin(key.encode()) in blocked_facts:
                counts['reserved_text_sentence_rows']+=1
            else:
                cell=unique[key]
                if component not in cell or sentence<cell[component]:
                    cell[component]=sentence
    banks={'validation':[],'test':[]}
    for key,home in unique.items():
        if len(homes[key])!=1:
            counts['duplicated_across_train_components_excluded']+=1
            continue
        component,text=next(iter(home.items()))
        salt=pin(pack([settings['donor_component_salt'],component]))
        role=('validation','test')[int(salt,16)%2]
        banks[role].append(Donor(component,text,geometry.content(key)))
    need(not ({v.component for v in banks['validation']}&{v.component for v in banks['test']}),'donor component crossed roles')
    return banks,dict(counts)


def readout(tok,stem,choices):
    prompt='Question: '+stem+'\n'+'\n'.join(l+'. '+c for l,c in zip(LABELS,choices,strict=True))+'\nAnswer:'
    base=tok.encode(prompt,add_special_tokens=False).ids
    codes=[]
    for label in LABELS:
        score=tok.encode(prompt+' '+label,add_special_tokens=False).ids
        need(len(score)==len(base)+1 and score[:-1]==base,'base conventional readout no longer has four exact append-one labels')
        codes.append(score[-1])
    need(len(set(codes))==4,'base conventional readout tokens are not distinct')
    return prompt,tuple(codes)


def origin_members(data,groups,settings):
    homes=defaultdict(set)
    for role in ('validation','test'):
        for i,row in enumerate(data[role]):
            for sent in sentences(row['support'],settings['minimum_sentence_words'],settings['maximum_sentence_words']):
                homes[canon(sent)].add(groups[role,i])
    return homes


def evaluate_role(role,data,anonymous,groups,role_components,blocked_groups,origins,donors,tok,settings):
    counters=Counter()
    for_term=defaultdict(set)
    for n,item in enumerate(donors):
        for term in item.words:
            for_term[term].add(n)
    lo,hi=settings['minimum_sentence_words'],settings['maximum_sentence_words']
    by_owner=defaultdict(dict)
    need(len(data)==len(anonymous) and all(type(r['ordinal']) is int and r['ordinal']==i for i,r in enumerate(anonymous)),
         'blind choices changed order or denominator')
    for i,row in enumerate(data):
        owner=groups[role,i]
        filtered=owner in blocked_groups
        blind=anonymous[i]
        need(set(blind)=={'ordinal','code','component_in_project_role','scoped_openbookqa_intersection','choices'} and
             blind['component_in_project_role'] is (owner in role_components) and blind['scoped_openbookqa_intersection'] is filtered and
             isinstance(blind['choices'],list) and len(blind['choices'])==4 and all(canon(x) for x in blind['choices']),
             'opaque options separated from the sealed source layout')
        if owner not in role_components or filtered:
            counters['source_component_reserved']+=1
            continue
        stems=geometry.content(canon(row['question']))
        variations=sentences(row['support'],lo,hi)
        if not stems or not variations:
            counters['no_natural_support_sentence']+=1
            continue
        normalized=tuple(canon(s) for s in blind['choices'])
        if len(set(normalized))!=4:
            counters['ambiguous_repeat_option']+=1
            continue
        terms=tuple(geometry.content(s) for s in normalized)
        prompt,ids=readout(tok,row['question'],blind['choices'])
        indices=set().union(*(for_term[t] for t in stems))
        passed=False
        for original in variations:
            original_name=canon(original)
            if origins[original_name]!={owner}:
                counters['origin_sentences_shared_by_multiple_eval_components']+=1
                continue
            if any(geometry.phrase_present(original_name,t) for t in normalized):
                counters['origin_sentences_repeating_an_entire_option']+=1
                continue
            orig_words=geometry.content(original_name)
            target=geometry.feature(orig_words,stems,terms)
            if not target[0]:
                counters['origin_sentences_without_question_overlap']+=1
                continue
            origin=geometry.geometry(tok,original,prompt,LABELS)
            if origin is None or origin[3]!=ids:
                counters['origin_sentence_missing_exact_label_geometry']+=1
                continue
            for ptr in sorted(indices):
                donor=donors[ptr]
                if geometry.feature(donor.words,stems,terms)!=target:
                    continue
                donor_name=canon(donor.text)
                if any(geometry.phrase_present(donor_name,t) for t in normalized) or not equal_geometry(tok,donor.text,prompt,LABELS,origin):
                    continue
                similarity=len(orig_words&donor.words)/len(orig_words|donor.words)
                edge=(-similarity,pin(pack([settings['pair_order_salt'],role,owner,donor.component,i,original_name,donor_name])), i)
                row_choice=by_owner[owner]
                if donor.component not in row_choice or edge<row_choice[donor.component]:
                    row_choice[donor.component]=edge
                passed=True
        counters['rows_with_matched_geometry' if passed else 'rows_without_matched_geometry']+=1
    adjacency={k:tuple((donor,str(candidate[-1])) for donor,candidate in sorted(options.items(),key=lambda pair:pair[1]))
               for k,options in by_owner.items() if options}
    found=geometry.maximum_matching(adjacency)
    need(len(found)==len({d for d,_ in found.values()}),'reused donor component')
    return {'screen_counts':dict(counters),'candidate_target_components':len(adjacency),'maximum_matched_components':len(found),
            'available_donor_sentences':len(donors),'available_donor_components':len({d.component for d in donors})}


def main():
    p=ArgumentParser(description=__doc__)
    cli(p)
    for field in ('source-census','anonymous-role-root','role-receipt'):
        p.add_argument('--'+field,type=Path,required=True)
    for field in ('source-census-sha256','role-receipt-sha256'):
        p.add_argument('--'+field,required=True)
    p.add_argument('--tokenizer',type=Path,required=True)
    args=p.parse_args()
    cfg=lock()
    settings=cfg['evidence']
    from tokenizers import Tokenizer
    need(args.output.parent.stat().st_mode&0o077==0 and not args.output.exists(),'fresh local evidence aggregate required')
    upstream=json.loads(checked(args.source_census,args.source_census_sha256,65536))
    sealed=json.loads(checked(args.role_receipt,args.role_receipt_sha256,65536))
    need(upstream['status']=='label_free_source_qualified' and upstream['source_lock_sha256']==LOCK_SHA and
         upstream['transport_sha256']==args.transport_sha256 and upstream['openbookqa_reservations_sha256']==args.openbookqa_reservations_sha256 and
         sealed['status']=='local_author_roles_sealed' and sealed['source_lock_sha256']==LOCK_SHA and
         sealed['first_label_free_source_sha256']==args.source_census_sha256 and sealed['cluster_transfers']==0 and
         sealed['model_inference_runs']==0, 'owner-local option or source receipt changed')
    verify_receipt(args.archive,args.transport_receipt,args.transport_sha256,cfg)
    checked(args.tokenizer,settings['llama_tokenizer_sha256'],32<<20)
    checked(args.tokenizer.with_name('tokenizer_config.json'),settings['llama_tokenizer_config_sha256'],2<<20)
    tok=Tokenizer.from_file(str(args.tokenizer))
    keys=reservation_keys(args.openbookqa_reservations,args.openbookqa_reservations_sha256)
    rows,digests=source_rows(args.archive,cfg,('question','support'))
    census,(groups,roles,touched)=qualify(rows,cfg,keys)
    need(upstream['decoded_member_sha256']==digests and all(upstream[k]==v for k,v in census.items()),'original source structure changed')
    banks,attrition=source_donors(rows,groups,roles,touched,keys[1],settings)
    origins=origin_members(rows,groups,settings)
    measures={}
    for role in ('validation','test'):
        leaf=args.anonymous_role_root/role/'reader'/'evidence-options.json'
        blind=json.loads(checked(leaf,sealed['role_seals'][role]['anonymous_choices_sha256'],4<<20))
        need(all(item['code']==pin(pack([cfg['study'],role,i])) for i,item in enumerate(blind)),'anonymous option identity does not replay')
        report=evaluate_role(role,rows[role],blind,groups,roles[role],touched,origins,banks[role],tok,settings)
        floor=settings[role+'_component_floor']
        measures[role]={**report,'structural_floor':floor,'passed':report['maximum_matched_components']>=floor}
    passed=all(r['passed'] for r in measures.values())
    output={'study':cfg['study'],'status':'structural_capacity_qualified' if passed else 'structural_capacity_stop',
            'source_census_sha256':args.source_census_sha256,'owner_blind_option_receipt_sha256':args.role_receipt_sha256,
            'native_truth_or_targets_opened':0,'native_model_calls':0,'held_prompts_or_pairs_written':0,
            'natural_sentence_donor_attrition':attrition,'roles':measures,'semantic_capacity_qualified':None}
    print(pack({'status':output['status'],'aggregate_sha256':write(args.output,pack(output))}).decode(),end='')
    return 0 if passed else 2


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(pack({'status':'E270-evidence-source-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
