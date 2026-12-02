"""Bind the full official benchmark and separately scoreable custody roles."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from transport import file_digest,inspect_zip,record,require,verified


HERE=Path(__file__).resolve().parent


def canon(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))


def stable(x):
    return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def surface_hash(normalized):
    return sha256(normalized.encode()).hexdigest()

def get_entry(row,labels):
    require(type(row.get('id')) is str and bool(row['id'].strip()),'Source ID not uniquely addressable')
    q=row['question']
    picks=q['choices']
    require(type(q['stem']) is str and q['stem'].strip() and len(picks)==len(labels)==4 and
            {r['label'] for r in picks}==set(labels) and row['answerKey'] in labels and
            all(type(r['text']) is str and r['text'].strip() for r in picks),'Malformed complete published four-choice row')
    basic=(row['id'],q['stem'],tuple((r['label'],r['text']) for r in picks),row['answerKey'])
    return basic


def aligned(main,additional,labels,expected):
    m={}; a={}
    for side,rows in ((m,main),(a,additional)):
        require(len(rows)==expected,'Wrong exact published row count')
        for row in rows:
            r=get_entry(row,labels)
            require(r[0] not in side,'Duplicate published ID')
            side[r[0]]=r
    require(m==a,'Published Additional questions, choices or target labels differ from Main')
    facts={}
    for r in additional:
        x=r.get('fact1')
        require(type(x) is str and canon(x),'Missing author originating fact')
        facts[r['id']]=x
    return list(m.values()),facts


def single(rows,labels,n):
    out=[get_entry(r,labels) for r in rows]
    require(len(out)==len({r[0] for r in out})==n,'Malformed full published main test denominator')
    return out


def partition(rows,facts,prior):
    """Connect exact originating fact/stem/complete-option keys, then remove dev collisions."""
    anchor={}
    prior_hit=set()
    p={x[0]:x[0] for ordered in rows.values() for x in ordered}

    def root(r):
        while p[r]!=r:
            p[r]=p[p[r]]
            r=p[r]
        return r

    for role in rows.values():
        for sid,q,choices,_ in role:
            h=canon(q)
            if surface_hash(h) in prior: prior_hit.add(sid)
            keys=(('fact',canon(facts[sid])),('stem',h),
                  ('complete-question',h,tuple(sorted(canon(text) for _,text in choices))))
            for k in keys:
                other=root(anchor.setdefault(k,sid))
                one=root(sid)
                a,b=sorted((other,one)); p[b]=a
    blocked={root(r[0]) for r in rows['held']}|{root(sid) for sid in prior_hit}
    dev=[row for row in rows['development'] if root(row[0]) not in blocked]
    role_counts={k:len({root(r[0]) for r in seq}) for k,seq in rows.items()}
    return dev,{k:root(k) for k in p},{'components_before_calibration_filter':role_counts,
         'calibration_rows_passing':len(dev),'calibration_components_passing':len({root(r[0]) for r in dev}),
         'direct_prior_questions_by_role':{k:sum(r[0] in prior_hit for r in seq) for k,seq in rows.items()},
         'shared_original_fact_or_question_groups':len({root(r[0]) for r in rows['held']} & {root(r[0]) for r in rows['development']})}


def render(item,spec):
    sid,stem,choices,gold=item
    return spec['prefix']+stem+'\n'+'\n'.join(label+'. '+text for label,text in choices)+'\n'+spec['suffix']


def token_readout(tok,text,labels):
    base=tok.encode(text,add_special_tokens=False).ids
    codes=[]
    for label in labels:
        completion=tok.encode(text+' '+label,add_special_tokens=False).ids
        require(len(completion)==len(base)+1 and completion[:-1]==base,'Exact one-token option continuation failed')
        codes.append(completion[-1])
    require(len(set(codes))==len(labels),'Option-row tokens collide')
    return codes


def out_role(path,role,items,lock,group,tok):
    path.mkdir(mode=0o700)
    prompts=[]; labels=[]; all_codes=set()
    for row in items:
        key,_,ordered,answer=row
        codes=stable([lock['study'],role,key])
        screen=render(row,lock['prompt'])
        order=[x[0] for x in ordered]
        toks=token_readout(tok,screen,order)
        all_codes.add(tuple(sorted(zip(order,toks))))
        prompts.append({'code':codes,'prompt':screen,'display_labels':order,'option_token_ids':toks})
        labels.append({'code':codes,'official_id':key,'correct_display_label':answer,'source_component':stable([lock['study'],group[key]])})
    require(len(all_codes)==1 if items else not all_codes,'Pinned label token identities depend on source row')
    a=record(path/'standard-input-private.json',{'study':lock['study'],'role':role,'rows':prompts})
    b=record(path/'standard-truth-private.json',{'study':lock['study'],'role':role,'rows':labels})
    return {'rows':len(items),'private_input_sha256':a,'private_truth_sha256':b}


def main(a):
    from tokenizers import Tokenizer

    cfg=verified(HERE/'E252_LOCK.json',a.lock_sha256)
    s=cfg['archive']; d=cfg['decisions']; labels=cfg['labels']
    receipt=verified(a.transport,a.transport_sha256)
    actual=inspect_zip(a.archive,s)
    require(receipt['source_lock_sha256']==a.lock_sha256 and all(receipt[k]==v for k,v in actual.items()),
            'Original transport entry did not match archive')
    require(file_digest(a.tokenizer)==cfg['prompt']['tokenizer_sha256'] and
            file_digest(a.tokenizer.with_name('tokenizer_config.json'))==cfg['prompt']['tokenizer_config_sha256'],
           'Wrong exact configured tokenizer')
    rows={}; facts={}; source_pins={}; evidence=True; disposition='exact-main-additional-joins'
    with ZipFile(a.archive) as z:
        for r in cfg['roles']:
            count=d['fixed_test_count' if r=='held' else 'raw_development_count']
            with z.open(s['member_base']+s['main'][r]) as f:
                native=f.read(2_000_001)
            source_pins[r+'_main']=sha256(native).hexdigest()
            m=[json.loads(x) for x in native.splitlines()]
            rows[r]=single(m,labels,count)
            with z.open(s['member_base']+s['additional'][r]) as f:
                full=f.read(2_000_001)
            source_pins[r+'_additional']=sha256(full).hexdigest()
            try:
                _,part=aligned(m,[json.loads(x) for x in full.splitlines()],labels,count)
                facts.update(part)
            except (KeyError,TypeError,ValueError):
                evidence=False
                disposition='additional-join-failed-standard-main-retained'
        with z.open(s['member_base']+s['openbook']) as f:
            book=f.read(2_000_001)
        source_pins['openbook']=sha256(book).hexdigest()
    require(not ({r[0] for r in rows['development']}&{r[0] for r in rows['held']}),'Official development and test ID collision')
    trial_a=sum(x[3]=='A' for x in rows['held'])/len(rows['held'])
    require(trial_a==cfg['official_scorer']['dummy_all_A_accuracy'],'Archive full test differs from the canonical all-A fixture')
    canonical_book=Counter(canon(fact) for fact in book.decode().splitlines() if fact.strip())
    book_link_ok=evidence and sum(canonical_book.values())==d['book_inventory_count'] and all(canonical_book[canon(v)]==1 for v in facts.values())
    if a.prior is not None:
        p=verified(a.prior,a.prior_sha256)
        require(p['normalization']=='nfkc-casefold-word-sequences' and isinstance(p['question_stem_sha256'],list) and
                all(type(x) is str and re.fullmatch(r'[0-9a-f]{64}',x) for x in p['question_stem_sha256']),
                'Wrong prior exposure projection')
        prior=set(p['question_stem_sha256'])
    else:
        require(a.prior_sha256 is None,'Missing audit artifact for the specified prior fingerprint pin')
        prior=set()
    groups={r[0]:r[0] for items in rows.values() for r in items}
    partition_report={'calibration_rows_passing':0,'calibration_components_passing':0}
    exact_dev=[]
    if evidence:
        exact_dev,groups,partition_report=partition(rows,facts,prior)
    has_calibration=(len(exact_dev)>=d['min_calibration_rows'] and
       partition_report['calibration_components_passing']>=d['min_calibration_components'])
    tok=Tokenizer.from_file(str(a.tokenizer))
    a.out.mkdir(mode=0o700)
    manifests={'standard_held':out_role(a.out/'held', 'held',rows['held'],cfg,groups,tok)}
    if has_calibration:
        manifests['standard_calibration']=out_role(a.out/'development','development',exact_dev,cfg,groups,tok)
    summary={'study':cfg['study'],'status':'full-official-standard-roster-locked','source_lock_sha256':a.lock_sha256,
             'transport_receipt_sha256':a.transport_sha256,'source_member_sha256':source_pins,'source_roles':manifests,
             'original_test_denominator':len(rows['held']),'native_test_canonical_all_a_accuracy':trial_a,
             'publisher_additional_alignment':disposition,'gold_fact_core_inventory_unique_matching_passed':book_link_ok,
             'calibration_components_disjoint_and_above_floor':has_calibration,'calibration_src_audit':partition_report,
             'official_train_or_hidden_payload_opened':False,'no_current_scores_or_model_checkpoints_opened':True,
             'prior_normalized_question_historical_projection_sha256':a.prior_sha256,
             'prior_exact_question_keys':len(prior),'unknown_historical_or_pretraining_exposure':True,
             'evidence_views_materialized':False,'question_or_answer_text_in_safe_summary':False}
    print(record(a.out/'source-safe.json',summary))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('archive','transport','tokenizer','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('lock-sha256','transport-sha256'):
        p.add_argument('--'+k,required=True)
    p.add_argument('--prior',type=Path)
    p.add_argument('--prior-sha256')
    main(p.parse_args())
