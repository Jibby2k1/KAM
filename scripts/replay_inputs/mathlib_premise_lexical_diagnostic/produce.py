"""Blind score generator for fixed statement-only banks."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import fsum, log1p, sqrt
import os
from pathlib import Path
import re
from time import perf_counter

HERE = Path(__file__).resolve().parent
PLAN = 'f6e7248eafc3a2c1a2627b8e960c1d528004f6c049fad2249cf0590d81f993c3'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open('x', encoding='utf-8') as file:
        json.dump(data,file,sort_keys=True,indent=2,allow_nan=False)
        file.write('\n')


def protocol():
    path=HERE/'protocol.json'
    assert digest(path)==PLAN
    return load(path)


def bm25(query, candidates, p):
    parse = re.compile(p['token_regex'])
    assert parse.findall('(const "Filter.Eventually")') == ['(', 'const', '"', 'Filter.Eventually', '"', ')']
    q = sorted(set(parse.findall(query)))
    docs=[Counter(parse.findall(text)) for text in candidates]
    lengths=[sum(c.values()) for c in docs]
    avg=fsum(lengths)/len(lengths)
    assert avg > 0
    idf={word: log1p((len(docs)-df+.5)/(df+.5))
         for word in q if (df:=sum(word in source for source in docs))>0}
    k,b=p['k1'], p['b']
    def score(source,length):
        normalizer=k*(1-b+b*length/avg)
        return fsum(weight*source[word]*(k+1)/(source[word]+normalizer)
                    for word,weight in idf.items() if word in source)
    return [score(source,length) for source,length in zip(docs,lengths,strict=True)]


def char_profile(text, widths):
    normal=' '.join(text.split())
    return Counter(normal[i:i+n] for n in widths for i in range(len(normal)-n+1))


def char_cosine(query,candidates,p):
    q=char_profile(query,p['n_values'])
    q2=sum(v*v for v in q.values())
    def score(text):
        x=char_profile(text,p['n_values'])
        product=sum(weight*x[key] for key,weight in q.items())
        magnitude=q2*sum(f*f for f in x.values())
        return product/sqrt(magnitude) if magnitude else 0.
    return [score(text) for text in candidates]


def controls(row, size, salt):
    fixed=list(range(size,0,-1))
    order=sorted(range(size),key=lambda i: sha256(f'{salt}\0{row}\0{i}'.encode()).digest())
    scores=[0]*size
    for rank,slot in enumerate(order):
        scores[slot]=size-rank
    return fixed,scores


def blind(rows,work):
    p=protocol()
    assert digest(rows)==p['source_rows_sha256']
    data=load(rows)
    expected=p['shapes']
    assert len(data)==len({row['id'] for row in data})==expected['banks']
    quota=expected['candidate_count']
    assert quota==expected['all_layout_rotations']==8
    records=[]
    start=perf_counter()
    for row in data:
        assert set(row)=={'id','query','candidates'}
        assert isinstance(row['query'],str)
        text=row['candidates']
        assert len(text)==quota and all(isinstance(v,str) for v in text)
        rotations=[]
        fixed,hash_scores=controls(row['id'],quota,p['slot_controls']['salt'])
        for shift in range(quota):
            items=text[shift:]+text[:shift]
            variants={'bm25':bm25(row['query'],items,p['bm25']),
                      'char_ngram':char_cosine(row['query'],items,p['character_baseline']),
                      'fixed_slot':fixed,'hash_rotation':hash_scores}
            rotations.append({name:[round(x,p['score_rounding_decimal_places']) for x in vals]
                              for name,vals in variants.items()})
        for shift in range(quota):
            for name in ('bm25','char_ngram'):
                old=rotations[0][name]
                assert rotations[shift][name]==old[shift:]+old[:shift]
        records.append({'id':row['id'],'candidate_strings_unique':len(set(text))==quota,'rotations':rotations})
    assert sum(row['candidate_strings_unique'] for row in records)==expected['unique_candidate_bank_sensitivity']
    score=work/'private-blind-scores.json'
    write(score,records)
    write(work/'blind-score-seal.json',{
        'protocol_sha256':PLAN,'visible_statement_rows_sha256':digest(rows),'private_scores_sha256':digest(score),
        'score_generator_sha256':digest(Path(__file__)), 'evaluator_sha256':digest(HERE/'evaluate.py'),
        'banks':len(records),'rotations_per_bank':quota,'proof_label_records_read_by_producer':0,
        'total_unfitted_cpu_scoring_seconds':perf_counter()-start
    })
    print('Blind premise score grid sealed before proof-label evaluation.')


if __name__=='__main__':
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for a in ('rows','work'):
        parser.add_argument('--'+a,type=Path,required=True)
    args=parser.parse_args()
    args.work.mkdir(mode=0o700)
    blind(args.rows,args.work)
