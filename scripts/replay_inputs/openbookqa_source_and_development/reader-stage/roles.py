"""Prepare label-free E252 wires and verify the isolated development release."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
from math import log
from pathlib import Path

from transport import file_digest,record,require,verified

HERE=Path(__file__).resolve().parent
KEY={'development':'standard_calibration','held':'standard_held'}


def alock(pin):
    p=verified(HERE/'READER_LOCK.json',pin)
    s=verified(HERE/'source-safe.json',p['source_safe_sha256'])
    c=verified(HERE/'E252_LOCK.json',p['source_lock_sha256'])
    require(s['status']=='full-official-standard-roster-locked' and s['source_lock_sha256']==p['source_lock_sha256'] and
            s['calibration_components_disjoint_and_above_floor'] and s['original_test_denominator']==500 and
            all(s['source_roles'][k]['rows']==p['expected_rows'][r] for r,k in KEY.items()) and s['study']==p['study']==c['study'],
            'Wrong fixed complete source cohort')
    return p,s,c


def passing(decision,pin,lock,lock_pin):
    require(decision is not None and pin is not None,'Held role requires a sealed separate development decision')
    a=verified(decision,pin)
    q=a['aggregate']
    require(a['study']==lock['study'] and a['status']=='untouched-development-competence-pass' and a['pass'] is True and
            a['source_safe_sha256']==lock['source_safe_sha256'] and a['reader_lock_sha256']==lock_pin and
            a['nominated_model']=='0-untouched-pretrained' and q['questions']==lock['expected_rows']['development'] and
            a['closed_role']=='development' and a['score_seals_authenticated_before_truth'] is True and
            len(a['ordered_terminal_sha256'])==1 and
            a['no_held_truth_opened'] is True and q['accuracy']>=lock['dev_gate']['minimum_accuracy'] and
            0<=q['mean_four_way_label_nll_nats']<log(4),
           'No matching positive untouched development competence seal')
    return a


def bucket(length, lock):
    allowed=lock['widths']; n=bisect_left(allowed,length)
    require(type(length) is int and 0<length<=allowed[-1],'Native prompt outside locked width')
    return allowed[n]


def layout(rows,lock):
    c=Counter(bucket(len(r['context']),lock) for r in rows)
    return [{'width':w,'rows':count,'b8_batches':(count+7)//8,'fill_duplicates':(-count)%8} for w,count in sorted(c.items())]


def materialize(src,tok,lock,source,role,receipts):
    rows_out=[]; tokenmap=None
    require(src['study']==lock['study'] and src['role']==role and len(src['rows'])==lock['expected_rows'][role], 'Wrong role token input')
    for r in src['rows']:
        require(set(r)=={'code','prompt','display_labels','option_token_ids'} and len(r['display_labels'])==4 and
                set(r['display_labels'])=={'A','B','C','D'} and type(r['prompt']) is str and r['prompt'].endswith('Answer:'),
                'Reader input carries labels or incompatible view fields')
        raw=tok.encode(r['prompt'],add_special_tokens=False).ids
        require(tok.decode(raw,skip_special_tokens=False)==r['prompt'],'Pinned question and choices failed exact textual roundtrip')
        mapping={}
        for label,option_id in zip(r['display_labels'],r['option_token_ids'],strict=True):
            complete=tok.encode(r['prompt']+' '+label,add_special_tokens=False).ids
            require(len(complete)==len(raw)+1 and complete[:-1]==raw and complete[-1]==option_id,'Source option token pins changed')
            mapping[label]=option_id
        if tokenmap is None: tokenmap=mapping
        require(mapping==tokenmap,'Shape-dependent option token IDs')
        rows_out.append({'code':r['code'],'context':raw,'display_labels':r['display_labels']})
    require(len({r['code'] for r in rows_out})==len(rows_out),'Duplicate opaque role source codes')
    return rows_out,tokenmap


def main(a):
    from tokenizers import Tokenizer

    lock,master,cfg=alock(a.lock_sha256)
    if a.role=='held':
        passing(a.dev_decision,a.dev_sha256,lock,a.lock_sha256)  # Gate before reading held source.
    else:
        require(a.dev_decision is None and a.dev_sha256 is None,'Development may not inherit a held release')
    want=master['source_roles'][KEY[a.role]]
    require(file_digest(a.tokenizer)==cfg['prompt']['tokenizer_sha256'] and
            file_digest(a.tokenizer.with_name('tokenizer_config.json'))==cfg['prompt']['tokenizer_config_sha256'],
           'Exact configured tokenizer differs')
    blind=verified(a.blind_input,want['private_input_sha256'])
    tok=Tokenizer.from_file(str(a.tokenizer))
    rows,tokens=materialize(blind,tok,lock,master,a.role,want)
    a.out.mkdir(mode=0o700)
    path=a.out/'wire-private.json'
    wire=record(path,{'study':lock['study'],'role':a.role,'rows':rows})
    print(record(a.out/'role-safe.json',{'study':lock['study'],'role':a.role,'status':'reader-only-fixed-role-materialized',
        'reader_lock_sha256':a.lock_sha256,'source_safe_sha256':lock['source_safe_sha256'],
        'private_input_sha256':want['private_input_sha256'],'wire_sha256':wire,
        'source_order_sha256':sha256(json.dumps([[r['code'],r['display_labels']] for r in rows],separators=(',',':')).encode()).hexdigest(),
        'role_rows':len(rows),'shapes':layout(rows,lock),'batch':lock['batch'],'option_label_token_ids':tokens,
        'dev_decision_sha256':a.dev_sha256,'truth_opened':False}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=KEY,required=True)
    for k in ('blind-input','tokenizer','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--lock-sha256',required=True)
    p.add_argument('--dev-decision',type=Path)
    p.add_argument('--dev-sha256')
    main(p.parse_args())
