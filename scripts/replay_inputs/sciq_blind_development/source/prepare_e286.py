"""Replay exact E270 validation edges and seal two blind local packets."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import e270_patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'e270'))
import evidence_e270 as evidence
from source_audit_e270 import canon, qualify, reservation_keys, source_rows
from transport_e270 import LOCK_SHA, checked, lock, need, pack, pin, verify_receipt, write

STUDY='kam-e286-sciq-blind-development-qualification-v1'
REVIEWERS=('a','b')
MODES=('source','donor')
LETTERS=('A','B','C','D')
ROWS=48
FLOOR=24

SOURCE_CENSUS='dd1cb3032f5c8932e6b4e0109e4e80981dd3bcf2651becef290f7c88447d97ee'
TRANSPORT='3c4d45f3fb85cd4e9f0c92e787ab8be1cb54790efa34fac78dafc0f680610170'
OBQA_SCOPE='77f6e3877791aeef1c9ff28f55fd66c606f5431d0fdc70ba48d5aeee2b4e9fc1'
ROLE_RECEIPT='0c8ec570c8aabc04af30fb8d92cce8002dc81e0844f1b8b8779c4099e447438c'
E270_CAPACITY='213a07c5296bf55d912952c5b1d8790dfe9e2a118b26832b3649bdd19f2ac337'
RUBRIC='93074aed1b91ee3c920ea2f68700bab7c96bd433d232718cf93cacc16bed4314'
PROTOCOL='4240d6aa6d89681016c216898ff03301142c2a678983297cbb9d3bda7b14a19d'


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
        public={'number':number,'question':row['question'],'choices':row['choices'],'clue':row[mode]}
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


def atomic_stage(destination,pairs,candidate_roster_sha,structural_capacity):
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
        receipt={'study':STUDY,'status':'blinded_development_review_ready','source_capacity_sha256':E270_CAPACITY,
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
    need(pin(checked(HERE/'PROTOCOL_E286.md',PROTOCOL,65536))==PROTOCOL,'protocol pin')
    need(pin(checked(HERE/'REVIEW_RULES_E286.md',RUBRIC,65536))==RUBRIC,'rubric pin')


def selection():
    # Only output capture is added. Matching criteria, counters and tie order are exact source bytes.
    ns=vars(evidence).copy()
    src=e270_patch.replay_selection(HERE/'e270'/'evidence_e270.py')
    exec(compile(src,'E270 evaluate_role with source capture','exec'),ns)
    return ns['evaluate_role']


def main():
    p=ArgumentParser(description=__doc__)
    for field in ('archive','transport','source-census','obqa-projection','role-receipt','e270-original',
                  'e270-predicate-replay','validation-blind-options','tokenizer','output'):
        p.add_argument('--'+field,type=Path,required=True)
    a=p.parse_args()
    source_pins()
    cfg=lock()
    settings=cfg['evidence']
    upstream=json.loads(checked(a.source_census,SOURCE_CENSUS,65536))
    roles_receipt=json.loads(checked(a.role_receipt,ROLE_RECEIPT,65536))
    original=checked(a.e270_original,E270_CAPACITY,65536)
    fast=checked(a.e270_predicate_replay,E270_CAPACITY,65536)
    need(original==fast,'E270 original and exact predicate replay differ')
    structure=json.loads(original)
    need(upstream['status']=='label_free_source_qualified' and upstream['source_lock_sha256']==LOCK_SHA and
         upstream['transport_sha256']==TRANSPORT and upstream['openbookqa_reservations_sha256']==OBQA_SCOPE and
         roles_receipt['status']=='local_author_roles_sealed' and roles_receipt['source_lock_sha256']==LOCK_SHA and
         roles_receipt['first_label_free_source_sha256']==SOURCE_CENSUS and roles_receipt['native_train_labels_decoded']==0 and
         structure['status']=='structural_capacity_qualified' and structure['source_census_sha256']==SOURCE_CENSUS and
         structure['owner_blind_option_receipt_sha256']==ROLE_RECEIPT and structure['native_truth_or_targets_opened']==0,
         'E270 qualified input chain differs')
    need(a.validation_blind_options.parent.parent.name=='validation' and
         a.validation_blind_options.name=='evidence-options.json','only the sealed validation anonymous option role can enter')
    verify_receipt(a.archive,a.transport,TRANSPORT,cfg)
    checked(a.tokenizer,settings['llama_tokenizer_sha256'],32<<20)
    checked(a.tokenizer.with_name('tokenizer_config.json'),settings['llama_tokenizer_config_sha256'],2<<20)
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(a.tokenizer))
    keys=reservation_keys(a.obqa_projection,OBQA_SCOPE)
    cases,digests=source_rows(a.archive,cfg,('question','support'))
    census,(groups,roles,touched)=qualify(cases,cfg,keys)
    need(upstream['decoded_member_sha256']==digests and all(upstream[k]==v for k,v in census.items()),
         'E270 source structure changed')
    banks,attrition=evidence.source_donors(cases,groups,roles,touched,keys[1],settings)
    need(attrition==structure['natural_sentence_donor_attrition'],'E270 training donor reservations changed')
    origins=evidence.origin_members(cases,groups,settings)
    blind=json.loads(checked(a.validation_blind_options,roles_receipt['role_seals']['validation']['anonymous_choices_sha256'],
                             4<<20))
    need(all(row['code']==pin(pack([cfg['study'],'validation',i])) for i,row in enumerate(blind)),
         'registered validation anonymous code mismatch')
    chosen,report=selection()('validation',cases['validation'],blind,groups,roles['validation'],touched,origins,
                              banks['validation'],tok,settings)
    expected=structure['roles']['validation']
    need(expected['passed'] is True and expected['structural_floor']==ROWS and
         report=={k:v for k,v in expected.items() if k not in ('passed','structural_floor')} and
         len(chosen)==report['maximum_matched_components']==463,'registered validation geometry changed')
    whole=pairs_for(chosen,cases['validation'],blind)
    ordered=pin(pack([{k:row[k] for k in ('pair','source_code','donor_component')} for row in whole]))
    receipt=atomic_stage(a.output,whole[:ROWS],ordered,len(whole))
    print(pack({'status':'blinded_development_review_ready','receipt_sha256':receipt,'pairs':ROWS,
                'presentations_per_reviewer':2*ROWS}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E286-prepare-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
