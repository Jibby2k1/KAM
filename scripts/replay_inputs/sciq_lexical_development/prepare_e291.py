"""Freeze local standard SciQ lexical predictions, without reading answers."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'e270'))
from geometry_e264 import content, phrase_present
from source_audit_e270 import canon, qualify, reservation_keys, source_rows
from transport_e270 import LOCK_SHA, checked, lock, need, pack, pin, verify_receipt, write

STUDY='kam-e291-sciq-validation-lexical-controls-v1'
SOURCE_CENSUS='dd1cb3032f5c8932e6b4e0109e4e80981dd3bcf2651becef290f7c88447d97ee'
TRANSPORT='3c4d45f3fb85cd4e9f0c92e787ab8be1cb54790efa34fac78dafc0f680610170'
OBQA_SCOPE='77f6e3877791aeef1c9ff28f55fd66c606f5431d0fdc70ba48d5aeee2b4e9fc1'
ROLE_RECEIPT='0c8ec570c8aabc04af30fb8d92cce8002dc81e0844f1b8b8779c4099e447438c'
PROTOCOL='6f2c4f854c9e7aa3f4fd8527a3d01bff2554ddd9dfbdf66a02e56371a1581732'

METHODS=('question_jaccard','question_overlap','support_literal_unique','support_term_overlap')
PANEL_KEYS=('official_validation','clean_nonempty_support')
LABELS='ABCD'
N=1000


def key(*fields):
    return pin(pack([STUDY,*fields]))


def require_owner(path):
    need(not path.is_symlink() and path.stat().st_mode&0o077==0,'expected owner-only nonsymlink custody')


def winner(scores):
    maximum=max(scores)
    tied=[i for i,s in enumerate(scores) if s==maximum]
    return {'choice':LABELS[tied[0]] if len(tied)==1 else None,
            'top_tie_size':len(tied),'zero_signal':maximum==0}


def jaccard(left,right):
    union=len(left|right)
    return Fraction(len(left&right),union) if union else Fraction(0)


def features(question,support,options):
    norm_options=tuple(canon(o) for o in options)
    norm_question=canon(question)
    norm_support=canon(support)
    need(len(norm_options)==4 and all(isinstance(o,str) and o.strip() for o in options) and norm_question,
         'invalid native query or four displayed choices')
    opts=tuple(content(o) for o in norm_options)
    question_terms=content(norm_question)
    support_terms=content(norm_support)
    mentioned=[LABELS[i] for i,o in enumerate(norm_options) if phrase_present(norm_support,o)]
    return mentioned,{
        METHODS[0]:winner([jaccard(question_terms,o) for o in opts]),
        METHODS[1]:winner([len(question_terms&o) for o in opts]),
        METHODS[2]:{'choice':mentioned[0] if len(mentioned)==1 else None,'top_tie_size':None,
                    'zero_signal':not mentioned},
        METHODS[3]:winner([len(support_terms&o) for o in opts]),
    }


def make_rows(cases,anonymous,groups,roles,touched,source_study):
    need(len(cases)==len(anonymous)==N,'registered validation choices or sources missing')
    records=[]
    for i,(row,wire) in enumerate(zip(cases,anonymous,strict=True)):
        component=groups['validation',i]
        in_role=component in roles['validation']
        blocked=component in touched
        code=pin(pack([source_study,'validation',i]))
        need(set(wire)=={'ordinal','code','component_in_project_role','scoped_openbookqa_intersection','choices'} and
             wire['ordinal']==i and wire['code']==code and wire['component_in_project_role'] is in_role and
             wire['scoped_openbookqa_intersection'] is blocked,'native option and source order or scope differs')
        present=bool(canon(row['support']))
        mentions,predictions=features(row['question'],row['support'],wire['choices'])
        records.append({'code':code,'group':key('source-validation-exact-component',component),
                        'covered':in_role and not blocked and present,'support_present':present,
                        'mentions':mentions,'predictions':predictions})
    return records


def source_pins():
    checked(HERE/'PROTOCOL_E291.md',PROTOCOL,65536)


def seal(root,rows):
    require_owner(root.parent)
    need(not root.exists(),'predictions already exist')
    with TemporaryDirectory(prefix='.lexical-',dir=root.parent) as scratch:
        base=Path(scratch)/'stage'
        base.mkdir(mode=0o700)
        private=base/'custody'
        private.mkdir(mode=0o700)
        body=write(private/'predictions.json',pack(rows))
        covered=[r for r in rows if r['covered']]
        groups={p:len({r['group'] for r in records}) for p,records in zip(PANEL_KEYS,(rows,covered),strict=True)}
        sizes={p:len(records) for p,records in zip(PANEL_KEYS,(rows,covered),strict=True)}
        result={'study':STUDY,'status':'validation_predictions_frozen_before_existing_truth_join',
                'role':'validation','scope_labels':PANEL_KEYS,'methods':METHODS,
                'source_census_sha256':SOURCE_CENSUS,'original_role_receipt_sha256':ROLE_RECEIPT,
                'protocol_sha256':PROTOCOL,'predictions_sha256':body,'panel_rows':sizes,'panel_components':groups,
                'official_support_nonempty':sum(r['support_present'] for r in rows),
                'mention_slot_counts_before_truth':dict(Counter(len(r['mentions']) for r in rows)),
                'native_answer_fields_decoded':0,'validation_truth_reads':0,'test_choice_or_answer_files_opened':0,
                'model_calls':0,'network_calls':0,'cluster_transfers':0}
        receipt=write(base/'receipt-safe.json',pack(result))
        need(not root.exists(),'predictions stage destination changed')
        base.rename(root)
    return receipt


def main():
    parser=ArgumentParser(description=__doc__)
    for leaf in ('archive','transport','source-census','obqa-projection','role-receipt','validation-blind-options','output'):
        parser.add_argument('--'+leaf,type=Path,required=True)
    a=parser.parse_args()
    source_pins()
    require_owner(a.output.parent)
    need(not a.output.exists(),'predictions stage must be frozen before truth')
    cfg=lock()
    upstream=json.loads(checked(a.source_census,SOURCE_CENSUS,65536))
    role=json.loads(checked(a.role_receipt,ROLE_RECEIPT,65536))
    need(upstream['status']=='label_free_source_qualified' and upstream['source_lock_sha256']==LOCK_SHA and
         upstream['transport_sha256']==TRANSPORT and upstream['openbookqa_reservations_sha256']==OBQA_SCOPE and
         role['status']=='local_author_roles_sealed' and role['source_lock_sha256']==LOCK_SHA and
         role['first_label_free_source_sha256']==SOURCE_CENSUS,
         'registered answer-free and validation option roles changed')
    need(a.validation_blind_options.name=='evidence-options.json' and a.validation_blind_options.parent.name=='reader' and
         a.validation_blind_options.parent.parent.name=='validation','expected sealed anonymous validation options only')
    verify_receipt(a.archive,a.transport,TRANSPORT,cfg)
    keys=reservation_keys(a.obqa_projection,OBQA_SCOPE)
    data,digests=source_rows(a.archive,cfg,('question','support'))
    scope,(groups,roles,touched)=qualify(data,cfg,keys)
    need(upstream['decoded_member_sha256']==digests and all(upstream[k]==v for k,v in scope.items()),
         'original source family map no longer replays')
    chosen=json.loads(checked(a.validation_blind_options,role['role_seals']['validation']['anonymous_choices_sha256'],4<<20))
    result=make_rows(data['validation'],chosen,groups,roles,touched,cfg['study'])
    receipt=seal(a.output,result)
    print(pack({'status':'validation_predictions_frozen','receipt_sha256':receipt,'official_validation_rows':len(result),
                'clean_covered_rows':sum(x['covered'] for x in result)}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E291-prepare-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
