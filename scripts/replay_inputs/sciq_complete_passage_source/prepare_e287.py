"""Local SciQ whole-support eligibility and blind validation packet staging."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'e270'))
import evidence_e270 as evidence
from geometry_e264 import content, geometry, maximum_matching, phrase_present
from geometry_precheck import equal_geometry
from source_audit_e270 import canon, qualify, reservation_keys, source_rows
from transport_e270 import LOCK_SHA, checked, lock, need, pack, pin, verify_receipt, write

STUDY='kam-e287-sciq-whole-support-development-v1'
REVIEWERS=('a','b')
MODES=('source','donor')
LETTERS=('A','B','C','D')
ROWS=48
FLOOR=24
MAX_WIDTH=1024

SOURCE_CENSUS='dd1cb3032f5c8932e6b4e0109e4e80981dd3bcf2651becef290f7c88447d97ee'
TRANSPORT='3c4d45f3fb85cd4e9f0c92e787ab8be1cb54790efa34fac78dafc0f680610170'
OBQA_SCOPE='77f6e3877791aeef1c9ff28f55fd66c606f5431d0fdc70ba48d5aeee2b4e9fc1'
ROLE_RECEIPT='0c8ec570c8aabc04af30fb8d92cce8002dc81e0844f1b8b8779c4099e447438c'
E286_STAGE='1a518ea5daab4b90559a2c0c2a55305dfc11b6c9653033dc4f563e2809d7b2e6'
E286_DECISION='2be3774eb9490821d90bdadc14ae43e16a1a755e0c7c57a499a3b17475d5fef6'
E286_STUDY='kam-e286-sciq-blind-development-qualification-v1'
PROTOCOL='546fd168bd59c9c1a182d67e317174c5c54cf827b412f01efa2b28c8d6be7702'
RUBRIC='497cae4cfbea46c0fe30a8c6c01d09c5667d26b576b95db831a28e6764c52ca0'


@dataclass(frozen=True)
class Passage:
    component: int
    exact: str
    norm: str
    content: frozenset
    sha256: str


def old_identity(kind, component):
    return pin(pack([E286_STUDY,kind,component]))


def exclusions(root,decision_path):
    protected=json.loads(checked(root/'receipt-safe.json',E286_STAGE,65536))
    decision=json.loads(checked(decision_path,E286_DECISION,65536))
    need(protected['study']==E286_STUDY and protected['role']=='validation' and protected['selected_pairs']==ROWS and
         decision['status']=='development_semantic_capacity_stop' and decision['joint_accepted_pairs']==4 and
         decision['joint_acceptance_floor']==24 and decision['packet_stage_sha256']==E286_STAGE,
         'prior sentence-level registered stop sealed receipt differs')
    old_pairs=root/'custody'/'pairs.json'
    need(old_pairs.stat().st_mode&0o077==0,'prior reserved rows are not owner-only')
    records=json.loads(checked(old_pairs,protected['selected_pairs_sha256'],1<<20))
    require_unique(records)
    need(len(records)==ROWS,'wrong number of previous reservations')
    prior={canon(row[mode]) for row in records for mode in MODES}
    need(len(prior)==2*ROWS,'reviewed previous source text unexpectedly duplicated')
    return {p['pair'] for p in records},{p['donor_component'] for p in records},prior


def donors(cases,groups,roles,touched,prior_donors,prior_clues,salt):
    owners=defaultdict(set)
    for role,rows in cases.items():
        for i,row in enumerate(rows):
            normalized=canon(row['support'])
            if normalized:
                owners[normalized].add((role,groups[role,i]))
    seen_prior=set()
    choices=defaultdict(set)
    counts=Counter()
    for i,row in enumerate(cases['train']):
        group=groups['train',i]
        exact=row['support']
        norm=canon(exact)
        opaque=old_identity('donor-component',group)
        if opaque in prior_donors:
            seen_prior.add(opaque)
            counts['prior_donor_component_rows']+=1
        elif group not in roles['train'] or group in touched:
            counts['cross_role_or_openbookqa_rows']+=1
        elif int(pin(pack([salt,group])),16)%2:
            counts['test_donor_partition_rows']+=1
        elif not norm:
            counts['empty_passage_rows']+=1
        elif owners[norm]!={('train',group)}:
            counts['nonunique_passage_rows']+=1
        elif any(phrase_present(norm,c) for c in prior_clues):
            counts['prior_clue_text_rows']+=1
        else:
            choices[group,norm].add(exact)
            counts['eligible_before_complete_paragraph_dedup']+=1
    need(seen_prior==prior_donors,'prior E286 donor component reservations not exactly recreated')
    bank=[]
    for (group,norm),texts in sorted(choices.items()):
        exact=min(texts)
        bank.append(Passage(group,exact,norm,content(norm),pin(exact.encode())))
    return bank,dict(counts)


def match(cases,blind,groups,val_groups,touched,excluded,prior_clues,bank,tok):
    choices_by_owner=defaultdict(dict)
    donor_index=defaultdict(set)
    for n,row in enumerate(bank):
        for term in row.content:
            donor_index[term].add(n)
    found_prior=set()
    counts=Counter()
    incoming=Counter()
    for ordinal,row in enumerate(cases):
        group=groups['validation',ordinal]
        opaque=old_identity('validation-component',group)
        wire=blind[ordinal]
        need(wire['ordinal']==ordinal and wire['component_in_project_role'] is (group in val_groups) and
             wire['scoped_openbookqa_intersection'] is (group in touched),'source role or anonymous choice identity changed')
        if opaque in excluded:
            found_prior.add(opaque)
            counts['previous_target_component_rows']+=1
            continue
        if group not in val_groups or group in touched:
            counts['cross_role_or_openbookqa_rows']+=1
            continue
        source=row['support']
        normalized=canon(source)
        options=tuple(canon(c) for c in wire['choices'])
        terms=content(canon(row['question']))
        source_terms=content(normalized)
        overlap=len(terms&source_terms)
        if not normalized:
            counts['empty_passage_rows']+=1
        elif len(set(options))!=4:
            counts['nonunique_choice_rows']+=1
        elif any(phrase_present(normalized,c) for c in options):
            counts['complete_choice_in_source_rows']+=1
        elif any(phrase_present(normalized,c) for c in prior_clues):
            counts['prior_clue_text_rows']+=1
        elif not overlap:
            counts['no_question_overlap_rows']+=1
        else:
            prompt,labels=evidence.readout(tok,row['question'],wire['choices'])
            target=geometry(tok,source,prompt,LETTERS)
            if target is None or target[3]!=labels or target[4]+1>MAX_WIDTH:
                counts['unalignable_or_over_width_rows']+=1
                continue
            source_sha=pin(source.encode())
            row_passed=False
            for n in set().union(*(donor_index[w] for w in terms)):
                candidate=bank[n]
                if len(candidate.content&terms)!=overlap:
                    continue
                incoming['question_matched_candidate_edges']+=1
                if any(phrase_present(candidate.norm,c) for c in options):
                    continue
                if not equal_geometry(tok,candidate.exact,prompt,LETTERS,target):
                    continue
                incoming['fully_matched_candidate_edges']+=1
                score=len(source_terms&candidate.content)/len(source_terms|candidate.content)
                order=(-score,key('edge',group,candidate.component,ordinal,source_sha,candidate.sha256),ordinal)
                by_donor=choices_by_owner[group]
                old=by_donor.get(candidate.component)
                if old is None or order<old[0]:
                    by_donor[candidate.component]=(order,source,candidate.exact)
                row_passed=True
            counts['row_has_candidate' if row_passed else 'row_no_matched_candidate']+=1
    need(found_prior==excluded,'prior E286 validation components not exactly recreated')
    graph={}
    for target,raw_edges in choices_by_owner.items():
        ranked=sorted(raw_edges.items(),key=lambda pair:pair[1][0])
        graph[target]=tuple((d,str(edge[0][2])) for d,edge in ranked)
    allocation=maximum_matching(graph)
    selected={}
    for target,(d,str_ordinal) in allocation.items():
        order,source,donor=choices_by_owner[target][d]
        need(str(order[2])==str_ordinal,'matched pair does not resolve exact original texts')
        selected[target]=(d,(order[2],source,donor))
    data={'screen_counts':dict(counts),'candidate_graph_counts':dict(incoming),'candidate_target_components':len(graph),
          'maximum_matched_components':len(selected),'bank_components':len({r.component for r in bank}),
          'bank_complete_supports':len(bank),'source_rows':len(cases)}
    need(sum(counts.values())==len(cases) and len({donor for donor,_ in selected.values()})==len(selected) and
         not (set(selected)&{donor for donor,_ in selected.values()}),'attrition or component matching invariants failed')
    return selected,data
def key(domain, *fields):
    return pin(pack([STUDY,domain,*fields]))


def pairs_for(selected, cases, anonymous):
    pairs=[]
    for owner,(donor,(ordinal,origin,other)) in selected.items():
        row=cases[ordinal]
        pairs.append({'pair':key('validation-component',owner),'donor_component':key('donor-component',donor),
                      'source_code':anonymous[ordinal]['code'],'question':row['question'],
                      'choices':dict(zip(LETTERS,anonymous[ordinal]['choices'],strict=True)),
                      'source':origin,'donor':other})
    pairs.sort(key=lambda row:(key('review-roster-order',row['pair']),row['pair']))
    need(len({r['pair'] for r in pairs})==len({r['source_code'] for r in pairs})==
         len({r['donor_component'] for r in pairs})==len(pairs),'duplicate component in full E286 pairing')
    need(not (set(selected)&{v[0] for v in selected.values()}),'source and donor components crossed roles')
    return pairs


def packets(pairs, reviewer):
    items=[]
    require_unique(pairs)
    for row in pairs:
        for mode in MODES:
            items.append((key('reviewer-order-'+reviewer,row['pair'],mode),row['pair'],mode,row))
    presentations=[]
    mapping=[]
    for number,(_,pair_id,mode,row) in enumerate(sorted(items),1):
        public={'number':number,'question':row['question'],'choices':row['choices'],'passage':row[mode]}
        presentations.append(public)
        mapping.append({'number':number,'pair':pair_id,'condition':mode,'source_code':row['source_code'],
                        'presentation_sha256':pin(pack(public))})
    return presentations,mapping


def require_unique(pairs):
    need(all(set(p)=={'pair','donor_component','source_code','question','choices','source','donor'} and
             all(isinstance(p[k],str) and p[k] for k in ('pair','donor_component','source_code','question','source','donor')) and
             set(p['choices'])==set(LETTERS) and all(isinstance(x,str) and x for x in p['choices'].values()) and
             canon(p['source'])!=canon(p['donor']) for p in pairs),'private pair record malformed')
    need(all(len(set(p[k] for p in pairs))==len(pairs)
             for k in ('pair','donor_component','source_code')),'reused private pair, donor or source code')


def jsonlines(rows):
    return b''.join(pack(row) for row in rows)


def atomic_stage(destination,pairs,candidate_roster_sha,structural_capacity,capacity_digest):
    require_unique(pairs)
    need(len(pairs)==ROWS and destination.parent.is_dir() and destination.parent.stat().st_mode&0o077==0 and
         not destination.exists(),'fixed review count and fresh owner-only destination required')
    with TemporaryDirectory(dir=destination.parent,prefix='.review-') as staging:
        root=Path(staging)/'stage'
        root.mkdir(mode=0o700)
        review=root/'reviewers'
        private=root/'custody'
        review.mkdir(mode=0o700)
        private.mkdir(mode=0o700)
        pins={}
        plan=write(private/'pairs.json',pack(pairs))
        for reviewer in REVIEWERS:
            # Each reviewer receives only the one packet and separate shared instructions.
            visible,mapping=packets(pairs,reviewer)
            pins[reviewer]={'presentations':len(visible),
                            'packet_sha256':write(review/f'reviewer-{reviewer}.jsonl',jsonlines(visible)),
                            'condition_map_sha256':write(private/f'map-{reviewer}.jsonl',jsonlines(mapping))}
        need(pins['a']['packet_sha256']!=pins['b']['packet_sha256'],'reviewer order not distinct')
        receipt={'study':STUDY,'status':'blinded_development_review_ready','source_capacity_sha256':capacity_digest,
                 'source_census_sha256':SOURCE_CENSUS,'e270_role_receipt_sha256':ROLE_RECEIPT,
                 'protocol_sha256':PROTOCOL,'rubric_sha256':RUBRIC,'role':'validation','source_candidates':structural_capacity,
                 'selected_pairs':len(pairs),'selected_unique_donors':len({p['donor_component'] for p in pairs}),
                 'joint_acceptance_floor':FLOOR,'all_candidates_ordered_commitment':candidate_roster_sha,
                 'selected_pairs_sha256':plan,'reviewers':pins,'new_native_answer_reads':0,'test_option_or_answer_reads':0,
                 'validation_truth_file_reads':0,'model_calls':0,'network_requests':0,'cluster_transfers':0}
        receipt_sha=write(root/'receipt-safe.json',pack(receipt))
        need(not destination.exists(),'fresh review destination changed')
        root.rename(destination)
    return receipt_sha


def source_pins():
    need(pin(checked(HERE/'PROTOCOL_E287.md',PROTOCOL,65536))==PROTOCOL,'protocol pin')
    need(pin(checked(HERE/'REVIEW_RULES_E287.md',RUBRIC,65536))==RUBRIC,'rubric pin')


def main():
    p=ArgumentParser(description=__doc__)
    for field in ('archive','transport','source-census','obqa-projection','role-receipt','e286-stage',
                  'e286-decision','validation-blind-options','tokenizer','output'):
        p.add_argument('--'+field,type=Path,required=True)
    a=p.parse_args()
    source_pins()
    need(a.output.parent.is_dir() and a.output.parent.stat().st_mode&0o077==0 and not a.output.exists(),
         'fresh owner-only study output required')
    cfg=lock()
    settings=cfg['evidence']
    upstream=json.loads(checked(a.source_census,SOURCE_CENSUS,65536))
    sealed=json.loads(checked(a.role_receipt,ROLE_RECEIPT,65536))
    need(upstream['status']=='label_free_source_qualified' and upstream['source_lock_sha256']==LOCK_SHA and
         upstream['transport_sha256']==TRANSPORT and upstream['openbookqa_reservations_sha256']==OBQA_SCOPE and
         sealed['status']=='local_author_roles_sealed' and sealed['source_lock_sha256']==LOCK_SHA and
         sealed['first_label_free_source_sha256']==SOURCE_CENSUS,
         'earlier authenticated component and local role receipts changed')
    need(a.validation_blind_options.name=='evidence-options.json' and a.validation_blind_options.parent.name=='reader' and
         a.validation_blind_options.parent.parent.name=='validation','only existing validation anonymous option role is allowed')
    verify_receipt(a.archive,a.transport,TRANSPORT,cfg)
    checked(a.tokenizer,settings['llama_tokenizer_sha256'],32<<20)
    checked(a.tokenizer.with_name('tokenizer_config.json'),settings['llama_tokenizer_config_sha256'],2<<20)
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(a.tokenizer))
    earlier_val,earlier_train,earlier_clues=exclusions(a.e286_stage,a.e286_decision)
    keys=reservation_keys(a.obqa_projection,OBQA_SCOPE)
    cases,digests=source_rows(a.archive,cfg,('question','support'))
    census,(groups,roles,touched)=qualify(cases,cfg,keys)
    need(upstream['decoded_member_sha256']==digests and all(upstream[k]==v for k,v in census.items()),
         'official question/support partition keys failed exact comparison')
    anonymous=json.loads(checked(a.validation_blind_options,sealed['role_seals']['validation']['anonymous_choices_sha256'],4<<20))
    need(len(anonymous)==len(cases['validation']) and all(
         row['code']==pin(pack([cfg['study'],'validation',i])) and len(row['choices'])==4
         for i,row in enumerate(anonymous)),'validation anonymous option role no longer replays')
    bank,attrition=donors(cases,groups,roles,touched,earlier_train,earlier_clues,settings['donor_component_salt'])
    selected,counts=match(cases['validation'],anonymous,groups,roles['validation'],touched,earlier_val,earlier_clues,bank,tok)
    whole=pairs_for(selected,cases['validation'],anonymous)
    passed=len(whole)>=ROWS
    ordered=pin(pack([{k:row[k] for k in ('pair','source_code','donor_component')} for row in whole]))
    result={'status':'structural_capacity_qualified' if passed else 'structural_capacity_stop','study':STUDY,
            'source_census_sha256':SOURCE_CENSUS,'e270_role_receipt_sha256':ROLE_RECEIPT,'e286_stage_sha256':E286_STAGE,
            'e286_registered_stop_sha256':E286_DECISION,'protocol_sha256':PROTOCOL,'rubric_sha256':RUBRIC,
            'role':'validation','unit':'publisher_complete_support_field','maximum_width_including_answer':MAX_WIDTH,
            'previous_target_components_reserved':len(earlier_val),'previous_donor_components_reserved':len(earlier_train),
            'previous_source_clues_reserved':len(earlier_clues),'donor_screen_counts':attrition,**counts,
            'floor':ROWS,'planned_review_pairs':ROWS if passed else 0,'all_candidates_ordered_commitment':ordered,
            'official_test_question_support_projection_reused_for_source_reservations':True,
            'official_test_option_answer_reader_or_scorer_openings':0,'validation_truth_reads':0,'network_calls':0,
            'model_or_gpu_calls':0,'native_label_decodes':0,'cluster_transfers':0,'semantic_capacity_qualified':None}
    with TemporaryDirectory(dir=a.output.parent,prefix='.e287-') as scratch:
        stage=Path(scratch)/'stage'
        stage.mkdir(mode=0o700)
        capacity_digest=write(stage/'capacity-safe.json',pack(result))
        packet_digest=None
        if passed:
            packet_digest=atomic_stage(stage/'review-private',whole[:ROWS],ordered,len(whole),capacity_digest)
        need(not a.output.exists(),'fresh output directory changed')
        stage.rename(a.output)
    print(pack({'status':result['status'],'capacity_sha256':capacity_digest,'packet_receipt_sha256':packet_digest,
                'matched_components':len(whole)}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E287-source-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
