"""Read author training release identity without decoding narrative or answer values."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from source_geometry import digest_key,require
from source_transport import file_digest,intake


HERE=Path(__file__).resolve().parent
TOKENS=re.compile(rb'"(?:[^"\\]|\\.)*"|[{}\[\],:]')
STRING=re.compile(rb'\s*("(?:[^"\\]|\\.)*")\s*[:,}]')
INTEGER=re.compile(rb'\s*([0-9]+)\s*[,}]')


def article_identity(raw):
    stack=[]
    prior=None
    key=None
    pid=None
    publisher=None
    qcount=0
    qas=0
    for m in TOKENS.finditer(raw):
        ch=raw[m.start()]
        if ch==34 and len(stack)==1 and prior in (123,44):
            key=json.loads(m.group())
            if key in ('idx','source'):
                value_start=m.end()
                while raw[value_start:value_start+1] in (b' ',b'\t'):
                    value_start+=1
                require(raw[value_start:value_start+1]==b':','Malformed source identity side of JSON')
                pattern=INTEGER if key=='idx' else STRING
                alias=pattern.match(raw,value_start+1)
                require(alias is not None,'Unexpected documented scalar source identity')
                if key=='idx':
                    require(pid is None,'Duplicate document identity key')
                    pid=int(alias[1])
                else:
                    require(publisher is None,'Duplicate original source key')
                    publisher=json.loads(alias[1])
        elif ch in (91,123):
            if len(stack)==1 and ch==91 and key=='qas':
                qas+=1
                stack.append(81)
            else:
                qcount+=int(stack==[123,81] and ch==123)
                stack.append(ch)
        elif ch in (93,125):
            want=(91,81) if ch==93 else (123,)
            require(stack and stack.pop() in want,'Unbalanced source JSON structure')
        prior=ch
    require(not stack and type(pid) is int and qas==1 and qcount>0,'Missing publisher document or query roster identity')
    return pid,publisher,qcount


def scan(archive,lock):
    meta=intake(archive,lock['archive'])
    tally={}
    pubs={}
    state=sha256()
    qtotal=0
    with ZipFile(archive) as z, z.open(meta['member']) as stream:
        for raw in stream:
            state.update(raw)
            pos,pub,questions=article_identity(raw)
            require(pos not in tally,'Publisher document identity repeats in its train member')
            tally[pos]=questions
            pubs[pub]=pubs.get(pub,0)+1
            qtotal+=questions
    spec=lock['archive']
    require(len(tally)==spec['train_passages'] and qtotal==spec['train_queries'],
            'Archive passage or query count disagrees with the primary paper')
    pool=sorted(tally,key=lambda i:digest_key(lock['roster']['id_salt'],i))[:lock['roster']['pool']]
    return pool,{'status':'train-identity-intake-complete','training_member_sha256':state.hexdigest(),
                 'source_archive_sha256':meta['archive_sha256'],'train_article_ids':len(tally),'train_query_counts':qtotal,
                 'registered_selected_pool_articles':len(pool),'pool_private_commitment':digest_key('E238/private-reservoir',pool),
                 'publisher_metadata_counts':{'known_upstream_CNN':sum(v for k,v in pubs.items() if isinstance(k,str) and k.casefold()=='cnn'),
                    'known_upstream_DailyMail':sum(v for k,v in pubs.items() if isinstance(k,str) and re.sub(r'[ _-]','',k.casefold())=='dailymail'),
                    'source_field_missing':pubs.get(None,0),'distinct_nonnull_source_tags':sum(k is not None for k in pubs)},
                 'native_passage_or_label_values_decoded':False,'official_dev_and_test_opened':False}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('archive','out'):
        p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    lock=json.loads((HERE/'SOURCE_LOCK.json').read_bytes())
    _,receipt=scan(a.archive,lock)
    with a.out.open('x') as f:
        json.dump(receipt,f,indent=2,sort_keys=True)
        f.write('\n')
