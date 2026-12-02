"""Materialize exactly one role of the locked E219 source for the E220 masked reader."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from common import HERE, HEX, bucket_for, checked, digest, key, plan, require, write

VOCAB=128256
ROLE_NAMES=('calibration','held')


def verify_release(decision,pin,cfg):
    data=checked(decision,pin)
    require(isinstance(data,dict),'calibration release must be a sealed decision object')
    arms={key(x) for x in cfg['checkpoints']}
    thresholds=data.get('thresholds')
    sealed=data.get('sealed_checkpoint_scores')
    selected=data.get('calibration_primary_selected')
    require(data.get('study')==cfg['study'] and data.get('role')=='calibration' and data.get('release_held') is True and
            data.get('protocol_sha256')==digest(HERE/'PROTOCOL_E220.md') and data.get('plan_sha256')==digest(HERE/'plan.json') and
            data.get('geometry_lock_sha256')==cfg['geometry_lock_sha256'] and
            data.get('scorer_opened_after_all_seals') is True and data.get('held_model_scores_opened') is False and
            isinstance(data.get('source_receipt_sha256'),str) and HEX.fullmatch(data['source_receipt_sha256']) and
            all(isinstance(f,dict) and set(f)==arms for f in (thresholds,sealed,selected)),
            'calibration did not release the registered held role from seven verified score seals')
    require(all(isinstance(row,dict) and set(row)=={'terminal_sha256','scores_sha256'} and
                all(isinstance(value,str) and HEX.fullmatch(value) for value in row.values()) for row in sealed.values()) and
            all(len({row[field] for row in sealed.values()})==len(arms) for field in ('terminal_sha256','scores_sha256')),
            'calibration release contains missing or malformed checkpoint seals')
    grid=cfg['threshold_grid']
    for arm in arms:
        threshold=thresholds[arm]
        require(type(threshold) in (str,int,float) and threshold in grid,
                'calibration threshold is outside the registered grid')
        profile=selected[arm]
        require(isinstance(profile,dict) and isinstance(profile.get('once'),dict),
                'calibration release lacks the selected 1x profile')
        once=profile['once']
        pairs=once.get('pairs')
        joint=once.get('joint_exact_pair')
        known=once.get('known_exact_owner')
        absent=once.get('absent_abstain')
        require(all(type(x) is int for x in (pairs,joint,known,absent)) and
                pairs==cfg['cases_per_role'] and max(0,known+absent-pairs)<=joint<=min(known,absent)<=max(known,absent)<=pairs and
                ((threshold=='never' and joint==known==0 and absent==pairs) or (threshold!='never' and joint>0)),
                'finite calibration threshold requires positive exact 1x pair utility')
    require(any(t!='never' for t in thresholds.values()),'all registered calibration checkpoints abstain')
    return data


def auth_input(root,role,cfg):
    geom=checked(root/'geometry-lock.json',cfg['geometry_lock_sha256'])
    prior=checked(root/'aggregate.json',cfg['e219_aggregate_sha256'])
    lex=checked(root/'calibration-lock.json',cfg['e219_calibration_lock_sha256'])
    prefix=geom['phase_and_stream_pins']
    chosen=prefix[f'{role}-reader.jsonl']
    require(geom['typed_oracle_exact_views']==960 and prior['registered_pair_source_gate_passed'] and
            prior['source_capacity'][role]['major_groups_selected']==cfg['major_families_per_role'] and
            prior['source_capacity'][role]['selected_pairs']==cfg['cases_per_role'] and lex['threshold']=='1' and
            chosen['row_count']==cfg['cases_per_role'] and prefix[f'{role}-scorer.jsonl']['row_count']==5*chosen['row_count'],
            'qualified E219 source or fixed lexical reference changed')
    path=root/f'{role}-reader.jsonl'
    require(digest(path)==chosen['sha256'],'authorized reader differs from geometry lock')
    return [json.loads(line) for line in path.read_bytes().splitlines()],chosen['sha256'],prefix[f'{role}-scorer.jsonl']['sha256']


def init_tokenizer(path,cfg):
    from tokenizers import Tokenizer
    require(digest(path)==cfg['stack_tokenizer_file_pins']['tokenizer.json'],'historical tokenizer bytes differ')
    tok=Tokenizer.from_file(str(path))
    labels=[]
    for tail in cfg['answer_tails']:
        ids=tok.encode(tail,add_special_tokens=False).ids
        require(len(ids)==1 and tok.decode(ids,skip_special_tokens=False)==tail,'answer letter is not an exact one-token continuation')
        labels.append(ids[0])
    bos=tok.token_to_id('<|begin_of_text|>')
    require(bos==128000 and len(set(labels))==2 and all(x<128000 for x in labels),'unexpected historical BOS/label IDs')
    return tok,bos,labels


def source_piece(tok,text):
    require(isinstance(text,str) and text and '\n' not in text and '\r' not in text and '\x00' not in text,
            'ambiguous authored title boundary')
    z=tok.encode(text,add_special_tokens=False).ids
    require(z and tok.decode(z,skip_special_tokens=False)==text and all(t<128000 for t in z),
            'authored title tokenization lacks a unique literal payload or uses special tokens')
    return z


def prompt_parts(tok,bos,cfg):
    fixed=cfg['candidate_prompt_pieces']
    def exact(text):
        row=tok.encode(text,add_special_tokens=False).ids
        require(row and tok.decode(row,skip_special_tokens=False)==text and max(row)<128000,
                'prompt template copy has unstable tokenizer treatment')
        return row
    tail=tok.encode('Answer:',add_special_tokens=False).ids
    require(all(tok.encode('Answer:'+text,add_special_tokens=False).ids==tail+tok.encode(text,add_special_tokens=False).ids for text in cfg['answer_tails']),
            'full answer boundary shifts label tokenization')
    return {'start':[bos]+exact(fixed['start']),'sighting':exact(fixed['sighting']),
            'repeat':exact(fixed['repeat']),'options':[exact(s) for s in fixed['options']]}


def compose(parts,candidate,sighting,mirror):
    shared=parts['start']+candidate+parts['sighting']+sighting+parts['repeat']
    bounds=[len(shared),len(shared)+len(sighting)]
    return shared+sighting+parts['options'][mirror],bounds


def release_and_prepare(args):
    cfg=plan()
    require(args.role in ROLE_NAMES,'unsupported phase')
    if args.role=='held':
        require(args.decision and args.decision_sha,'held needs a complete authorized calibration decision')
        verify_release(args.decision,args.decision_sha,cfg)
    else:
        require(args.decision is None and args.decision_sha is None,'calibration cannot use a held release')
    data,source_pin,scorer_pin=auth_input(args.e219,args.role,cfg)
    tok,bos,labels=init_tokenizer(args.tokenizer,cfg)
    parts=prompt_parts(tok,bos,cfg)
    literal=cfg['candidate_prompt_pieces']
    seen_qids=set()
    bank_rows={}
    output=[]
    buckets=Counter()
    for source in data:
        require(set(source)=={'pair_id','candidate_rows','queries'} and HEX.fullmatch(source['pair_id']) and
                len(source['candidate_rows'])==cfg['candidates_per_case'] and len(source['queries'])==5,
                'unknown source metadata fields or incomplete candidate/view roster')
        original=dict(source['candidate_rows'])
        require(len(original)==8 and all(re.fullmatch(r'[0-9]{2}-[0-9]{4}\.[0-9]{2}',k) for k in original),
                'bank exact code paths are not unique')
        codes=tuple(original)
        text_tokens={code:source_piece(tok,text) for code,text in original.items()}
        require(len({tuple(ids) for ids in text_tokens.values()})==8,'distinct bank rows tokenize to a duplicate title path')
        for code,ids in text_tokens.items():
            require(code not in bank_rows or bank_rows[code]==ids,'canonical bank row changed across episodes')
            bank_rows[code]=ids
        by_title=defaultdict(dict)
        for row in source['queries']:
            require(set(row)=={'query_id','mentions'} and HEX.fullmatch(row['query_id']) and row['query_id'] not in seen_qids and
                    len(row['mentions']) in (1,2) and len(set(row['mentions']))==1,'wrong source query identity or repeated literal')
            seen_qids.add(row['query_id'])
            text=row['mentions'][0]
            repeat=str(len(row['mentions']))
            require(repeat not in by_title[text],'source repeats or a scope was duplicated')
            by_title[text][repeat]=row['query_id']
        require(len(by_title)==3 and sorted(len(v) for v in by_title.values())==[1,2,2],
                'one distinct-owner and two paired repeated cues required in each episode')
        compiled=[]
        maximum=0
        for text,ids_by_count in sorted(by_title.items(),key=lambda v:sorted(v[1].values())[0]):
            observed=source_piece(tok,text)
            for c in codes:
                for m in (0,1):
                    ids,(a,b)=compose(parts,text_tokens[c],observed,m)
                    expect=literal['start']+original[c]+literal['sighting']+text+literal['repeat']+text+literal['options'][m]
                    require(tok.decode(ids[1:],skip_special_tokens=False)==expect and ids[a:b]==observed and a>0 and
                            b<len(ids)-1,'full piecewise carrier does not decode to the registered literal prompt')
                    maximum=max(maximum,len(ids))
            compiled.append({'sighting':observed,'query_ids_by_count':ids_by_count})
        w=bucket_for(maximum,cfg)
        buckets[str(w)]+=10
        output.append({'pair_id':source['pair_id'],'row_codes':codes,'cues':compiled,'width':w})
    require(len(output)==len({r['pair_id'] for r in output})==96 and len(seen_qids)==480 and sum(buckets.values())==960,
            'incorrect exact role outcome denominator')
    args.output.mkdir(mode=0o700)
    reader=write(args.output/'reader-wire.json',{'study':cfg['study'],'role':args.role,'prompt_parts':parts,
                  'deduplicated_canonical_title_ids':bank_rows,'episodes':output},sync=True)
    receipt={'study':cfg['study'],'role':args.role,'geometry_lock_sha256':cfg['geometry_lock_sha256'],
             'protocol_sha256':digest(HERE/'PROTOCOL_E220.md'),'plan_sha256':digest(HERE/'plan.json'),
             'authorized_reader_e219_sha256':source_pin,'scorer_e219_sha256':scorer_pin,
             'model_wire_sha256':reader,'checkpoint_selection_sha256':cfg['model']['selection_sha256'],
             'candidates_per_episode':8,'episodes':96,'query_views':480,'true_gpu_b8_batches':960,
             'width_counts_in_b8_batches':dict(buckets),'distinct_tokenized_titles':len(bank_rows),
             'all_prompt_text_and_answer_ids_roundtrip':True,'every_title_token_path_unique_within_episode':True,
             'source_constituent_role_only_opened':True,'scorer_e219_opened':False,
             'tokenizer_sha256':digest(args.tokenizer),'label_ids':labels,
             'calibration_release_sha256':args.decision_sha,'model_inference_used':False}
    print(write(args.output/'source-receipt.json',receipt,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',required=True,choices=ROLE_NAMES)
    for name in ('e219','tokenizer','output'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--decision',type=Path)
    p.add_argument('--decision-sha')
    release_and_prepare(p.parse_args())
