"""Opened roles project only question and support; emit typed source aggregates."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import re
import unicodedata
from zipfile import ZipFile

from label_free_json import projection, STRING
from transport_e270 import LOCK_SHA, checked, lock, need, pack, pin, verify_receipt, write
from pathlib import Path


SPACE = b' \t\r\n'
ROLE_ORDER=('train','validation','test')
WORD = re.compile(r'\w+')
END_SENTENCE=re.compile(r'[.!?](?=\s|$)')
ABBREVIATION=re.compile(r'(?:\b(?:mr|ms|mrs|dr|st|etc|vs|fig|eq|no|vol|approx)|\b[A-Za-z]|\b(?:e\.g|i\.e|a\.m|p\.m))\.$',re.I)
HEX=re.compile(r'[0-9a-f]{64}\Z')


def canon(value):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC',value).casefold()))


def normalize_hash(value):
    return pin(canon(value).encode())


def row_spans(raw):
    """Walk an authenticated JSON array. Skip inner scalar spans until projection."""
    def ws(i):
        while i<len(raw) and raw[i] in SPACE:
            i+=1
        return i
    cursor=ws(0)
    need(raw[cursor:cursor+1]==b'[','publisher split is not a JSON array')
    cursor=ws(cursor+1)
    while raw[cursor:cursor+1]!=b']':
        need(raw[cursor:cursor+1]==b'{','publisher split has a non-object row')
        start=cursor
        balance=[]
        while cursor<len(raw):
            token=raw[cursor]
            if token==34:
                string=STRING.match(raw,cursor)
                need(string is not None,'broken source string frame')
                cursor=string.end()
                continue
            if token in (123,91):
                balance.append(125 if token==123 else 93)
            elif token in (125,93):
                need(balance and balance.pop()==token,'broken source object frame')
                if not balance:
                    cursor+=1
                    break
            cursor+=1
        need(not balance and cursor>start and cursor<=len(raw),'unterminated source row')
        yield raw[start:cursor]
        cursor=ws(cursor)
        if raw[cursor:cursor+1]==b']':
            break
        need(raw[cursor:cursor+1]==b',','publisher row delimiter differs')
        cursor=ws(cursor+1)
        need(raw[cursor:cursor+1]!=b']','trailing publisher row delimiter')
    need(ws(cursor+1)==len(raw),'trailing publisher array bytes')


def source_rows(path,cfg,fields):
    result={}
    sha={}
    with ZipFile(path) as archive:
        for role in ROLE_ORDER:
            m=cfg['roles'][role]
            with archive.open(m['member']) as entry:
                raw=entry.read(m['decoded_cap']+1)
            need(0<len(raw)<=m['decoded_cap'],'publisher member exceeded frozen decoded bound')
            sha[role]=pin(raw)
            selected=fields[role] if isinstance(fields,dict) else fields
            rows=[projection(row,selected) for row in row_spans(raw)]
            need(len(rows)==m['rows'],'exact publisher row count changed')
            need(all(isinstance(r['question'],str) and canon(r['question']) and isinstance(r['support'],str) for r in rows),
                 'published question/support types changed')
            result[role]=rows
    return result,sha


def sentences(passage,minimum,maximum):
    """Literal complete sentence units with conservative fixed English delimiters."""
    pos=0
    segments=[]
    for m in END_SENTENCE.finditer(passage):
        raw=passage[pos:m.end()]
        if ABBREVIATION.search(raw):
            continue
        pos=m.end()
        sent=raw.strip()
        words=canon(sent).split()
        if minimum<=len(words)<=maximum and '\n' not in sent and '\r' not in sent and sent and sent[0].isupper():
            segments.append(sent)
    return tuple(segments)


def components(data):
    corpus=[(role,k,record) for role in ROLE_ORDER for k,record in enumerate(data[role])]
    leaders=list(range(len(corpus)))
    associated={}
    def root(idx):
        while leaders[idx]!=idx:
            leaders[idx]=leaders[leaders[idx]]
            idx=leaders[idx]
        return idx
    for idx,(_,_,item) in enumerate(corpus):
        keyed=(('stem',canon(item['question'])),('support',canon(item['support'])))
        for field,text in keyed:
            if text:
                earlier=associated.setdefault((field,text),idx)
                one,two=sorted((root(idx),root(earlier)))
                leaders[two]=one
    roots={(role,k):root(i) for i,(role,k,_) in enumerate(corpus)}
    counts={role:{roots[role,i] for i in range(len(data[role]))} for role in ROLE_ORDER}
    return roots,counts


def reservation_keys(path,sha):
    if path is None:
        need(sha is None,'reservation digest supplied without file')
        return set(),set(),'unavailable'
    row=json.loads(checked(path,sha,4 << 20))
    need(set(row)=={'scheme','scope','e252_source_safe_sha256','e264_packet_receipt_sha256','question_stem_sha256','fact_sha256','no_native_answer_values_decoded'} and
         row['scheme']=='nfkc-casefold-word-sequence-sha256-v1' and row['scope']=='E252 official dev/test plus all E264 reviewer clues' and
         row['e252_source_safe_sha256']=='20d84c6fb006858a4b498a3696bba6ac4cb980dbdf489818dd5608d0bc2bc84b' and
         row['e264_packet_receipt_sha256']=='825b7a74ebb756f27cc76bc82fb4837c5c4d856da3df0db1ee3c616f198c4b35' and
         row['no_native_answer_values_decoded'] is True,'OpenBookQA reservation authority does not match registered scope')
    for k in ('question_stem_sha256','fact_sha256'):
        values=row[k]
        need(values==sorted(set(values)) and all(isinstance(x,str) and HEX.fullmatch(x) for x in values), 'invalid opaque reservation digest sequence')
    need(500<=len(row['question_stem_sha256'])<=1000 and 96<=len(row['fact_sha256'])<=1096,
         'OpenBookQA reservation count outside scoped archive')
    return set(row['question_stem_sha256']),set(row['fact_sha256']),row['scope']


def qualify(data,cfg,keys):
    roots,boundaries=components(data)
    stems,facts,scope=keys
    overlap={}
    result={}
    evidence=cfg['evidence']
    for role,rows in data.items():
        stem_hits={i for i,r in enumerate(rows) if normalize_hash(r['question']) in stems}
        fact_hits={i for i,r in enumerate(rows) if r['support'] and
                   (normalize_hash(r['support']) in facts or any(normalize_hash(x) in facts for x in sentences(r['support'],1,1000)))}
        overlap[role]=stem_hits|fact_hits
        result[role]={'official_rows':len(rows),'nonempty_support':sum(bool(canon(row['support'])) for row in rows),
                      'components':len(boundaries[role]),'direct_openbookqa_stem_overlaps':len(stem_hits),
                      'direct_openbookqa_fact_overlaps':len(fact_hits),
                      'rows_with_fixed_natural_sentence_geometry':sum(bool(sentences(r['support'],evidence['minimum_sentence_words'],
                                                                                evidence['maximum_sentence_words'])) for r in rows)}
    held=boundaries['test']
    calib=boundaries['validation']-held
    fit=boundaries['train']-(boundaries['validation']|held)
    scoped={'train':fit,'validation':calib,'test':held}
    touched={roots[r,i] for r in ROLE_ORDER for i in overlap[r]}
    for role in ROLE_ORDER:
        result[role]['project_independent_components']=len(scoped[role])
        result[role]['project_independent_rows']=sum(roots[role,i] in scoped[role] for i in range(len(data[role])))
        result[role]['openbookqa_exact_clean_components'] = len(scoped[role]-touched) if scope!='unavailable' else None
    overall={'scope':'exact full normalized question/passages among named official splits', 'role_source_counts':result,
             'whole_components_shared_by_official_roles':{'train_validation':len(boundaries['train']&boundaries['validation']),
                 'train_test':len(boundaries['train']&held),'validation_test':len(boundaries['validation']&held)},
             'cross_corpus_projection_scope':scope,'conventional_publisher_test_rows':len(data['test'])}
    return overall,(roots,scoped,touched)


def cli(parser):
    for path in ('archive','transport-receipt','output'):
        parser.add_argument('--'+path,required=True,type=Path)
    parser.add_argument('--transport-sha256',required=True)
    parser.add_argument('--openbookqa-reservations',type=Path)
    parser.add_argument('--openbookqa-reservations-sha256')


def main():
    p=ArgumentParser(description=__doc__)
    cli(p)
    args=p.parse_args()
    cfg=lock()
    need(args.output.parent.stat().st_mode&0o077==0 and not args.output.exists(),'fresh owner-only source aggregate required')
    verify_receipt(args.archive,args.transport_receipt,args.transport_sha256,cfg)
    keys=reservation_keys(args.openbookqa_reservations,args.openbookqa_reservations_sha256)
    rows,sha=source_rows(args.archive,cfg,('question','support'))
    census,_=qualify(rows,cfg,keys)
    output={'study':cfg['study'],'status':'label_free_source_qualified','source_lock_sha256':LOCK_SHA,
            'transport_sha256':args.transport_sha256,'decoded_member_sha256':sha,
            'openbookqa_reservations_sha256':args.openbookqa_reservations_sha256,
            'native_answers_or_options_decoded':0,'native_rows_exported':0,'model_inference_runs':0,**census}
    print(pack({'status':output['status'],'source_aggregate_sha256':write(args.output,pack(output))}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E270-label-free-source-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
