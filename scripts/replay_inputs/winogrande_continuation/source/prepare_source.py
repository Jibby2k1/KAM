"""Materialize only a source role authorized by the E191 custody boundary."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from pathlib import Path
import json

from common import HERE, checked, digest, plan, read, require, write

FRONT='Resolve the pronoun marked << >> in this passage. The names marked [[ ]] are the two candidates.\nPassage:\n'
CHOICES='\nChoices:\nA. {a}\nB. {b}\nReply with A or B.\nAnswer:'
MARK={'A':('[[',']]'),'B':('[[',']]'),'Pronoun':('<<','>>')}
NATIVE={'dev':'author validation','held':'author test'}


def open_tokenizer(path,cfg):
    from tokenizers import Tokenizer
    require(digest(path)==cfg['stack_tokenizer_file_pins']['tokenizer.json'],'registered tokenization changed')
    return Tokenizer.from_file(str(path))


def intersection(a,b):
    return a[0]<b[1] and b[0]<a[1]


def marked_text(row):
    source=row['snippet']; geometry=row['spans']
    require(set(geometry)==set(MARK) and not any(k in source for m in MARK.values() for k in m),
            'source mark geometry or delimiter differs')
    ranges=sorted((s['char'][0],s['char'][1],name) for name,s in geometry.items())
    cursor=offset=0
    effective={}; names={}; output=[]
    for x,y,mark in ranges:
        require(0<=cursor<=x<y<=len(source),'annotated spans overlap or leave original snippet')
        head,tail=MARK[mark]
        text=source[x:y]; segment=source[cursor:x]
        require(not any(c in text for c in '\r\n\t'),'a marked mention crosses source lines')
        origin=len(FRONT)+offset+len(segment)
        effective[mark]={'window':(origin,origin+len(head)+len(text)+len(tail)),
                         'original_span':(origin+len(head),origin+len(head)+len(text))}
        names[mark]=text
        output.extend((segment,head,text,tail)); offset+=len(segment)+len(head)+len(text)+len(tail)
        cursor=y
    output.append(source[cursor:]); passage=''.join(output)
    require(len(passage)==len(source)+sum(len(a)+len(b) for a,b in MARK.values()),'source edit exceeded marker insertion')
    return passage,names,effective


def nearest_source(row):
    spans={n:tuple(v['char']) for n,v in row['spans'].items()}
    p=spans['Pronoun']
    def gap(x): return (max(p[0]-x[1],x[0]-p[1],0),x[0])
    return 'A' if gap(spans['A'])<gap(spans['B']) else 'B'


def label_ids(tok,cfg):
    answer=[tok.encode(s,add_special_tokens=False).ids for s in cfg['label_token_tail']]
    require(all(len(x)==1 for x in answer) and answer[0]!=answer[1],'A/B labels are not two distinct tokens')
    return [x[0] for x in answer]


def render(row,tok,cfg,label_tokens):
    passage,names,marks=marked_text(row)
    start,stop=len(FRONT),len(FRONT)+len(passage)
    out=[]
    source_carriers=[]
    for index,(a,b) in enumerate((('A','B'),('B','A'))):
        prefix=FRONT+passage+CHOICES.format(a=names[a],b=names[b])
        enc=tok.encode(prefix,add_special_tokens=False)
        ids=enc.ids; offsets=enc.offsets
        require(len(ids)==len(offsets) and all(len(ids)>0 and tok.encode(prefix+text,add_special_tokens=False).ids==ids+[which]
              for text,which in zip(cfg['label_token_tail'],label_tokens,strict=True)), 'completion breaks prefixed A/B token boundary')
        require(len(ids)<=cfg['bucket_ceilings'][-1],'a source row exceeds physical token ceiling')
        effective={}
        for r,mark in marks.items():
            v=mark['original_span']; keys=[i for i,offset in enumerate(offsets) if intersection(offset,mark['window'])]
            need_text=[i for i in range(*v) if not prefix[i].isspace()]
            require(keys and all(any(offsets[j][0]<=i<offsets[j][1] for j in keys) for i in need_text),
                    'subtoken offsets fail exact annotated string coverage')
            effective[r]=keys
        passage_keys=[i for i,loc in enumerate(offsets) if intersection(loc,(start,stop))]
        whole_background={i for i,(lo,hi) in enumerate(offsets) if start<=lo<hi<=stop}
        require(passage_keys and all(set(effective[role])<=set(passage_keys) for role in MARK),'anchor keys leave marked passage')
        marked=set(effective['A']+effective['B']+effective['Pronoun'])
        pronoun=effective['Pronoun']
        radius=cfg['local_pronoun_radius']
        recent=set(range(max(0,min(pronoun)-radius),min(len(ids),max(pronoun)+radius+1)))
        retained=sorted((set(range(len(ids)))-whole_background)|marked|recent)
        require(set(retained)<=set(range(len(ids))) and marked<=set(retained) and len(ids)-1 in retained,
                'protected original or query token removed')
        position={'context':ids,'keep':retained,'view':index}
        source_carriers.append(([ids[j] for j in passage_keys],effective,[j for j in passage_keys if j in retained]))
        out.append(position)
    require(source_carriers[0]==source_carriers[1], 'native marked passage, subtoken anchors or its restricted keys differ across mirrors')
    return out,names


def read_dev_only(path):
    # The source custodian serialized sorted, indented two-role objects. Unbuffered IO
    # stops at the dev array terminator and never consumes the next field body.
    lines=[b'[\n']; n=0
    with path.open('rb',buffering=0) as handle:
        for line in (b'{\n',b'  "dev": [\n'):
            got=handle.readline();n+=len(got);require(got==line,'source custody envelope changed')
        while True:
            line=handle.readline();n+=len(line)
            require(line,'closed development array terminator missing')
            if line==b'  ],\n':
                lines.append(b']\n');break
            lines.append(line)
    return json.loads(b''.join(lines)),n


def verify_dev_gate(path,sha,cfg):
    require(path is not None and sha,'held is locked until exact dev decision is supplied')
    d=checked(path,sha)
    require(d['study']==cfg['study'] and d['role']=='dev' and d['plan_sha256']==digest(HERE/'plan.json')
            and d['protocol_sha256']==digest(HERE/'PROTOCOL.md') and d['rows']==cfg['source_roles']['dev']
            and d['competence']['passed'] and d['competence']['point_full_pooled_exact']>=cfg['gate']['minimum_untouched_full_pooled_dev_accuracy']
            and d['competence']['point_margin_over_nearest']>0 and d['score_complete'], 'held gate is not open')
    return d


def geometry_fixture(tok,cfg):
    source='Zoë met Maëlys in a gallery beside a wide wooden doorway. The host announced two changes, and a bell rang. Later, she smiled.'
    values={'A':'Zoë','B':'Maëlys','Pronoun':'she'}
    row={'snippet':source,'spans':{x:{'char':[source.index(v),source.index(v)+len(v)]} for x,v in values.items()}}
    labels=label_ids(tok,cfg); rows,names=render(row,tok,cfg,labels)
    require(names==values and nearest_source(row)=='B' and [x['view'] for x in rows]==[0,1]
            and all(r['context'] for r in rows), 'generated annotated projection differs')
    prompt,names,_=marked_text(row)
    require(prompt.replace('[[','').replace(']]','').replace('<<','').replace('>>','')==source,'generated source roundtrip differs')
    return {'generated_unicode_offset_and_mirror_roundtrip':True,'label_tokens':labels,'annotated_passage_identical':True}


def prepare(args):
    cfg=plan(); tokenizer=open_tokenizer(args.tokenizer,cfg)
    fixture=geometry_fixture(tokenizer,cfg); labels=fixture['label_tokens']
    role=args.role; metadata=args.source_root/'receipts'
    author=checked(metadata/'source-qualification.json',cfg['source_qualification_sha256'])
    verification=checked(metadata/'independent-source-readback.json',cfg['source_readback_sha256'])
    require(author['source_split_census'][role]['admitted_count']==cfg['source_roles'][role] and verification['independent_join_verified'], 'E188 did not certify expected split')
    map_file=args.source_root/'blinded-private/source-map.json'
    gold_file=args.source_root/'scorer-private/source-labels.json'
    if role=='held':
        verify_dev_gate(args.dev_decision,args.dev_sha,cfg)
        source=checked(map_file,cfg['original_source_map_sha256'])[role]
        gold=checked(gold_file,cfg['original_scorer_sha256'])[role]
        read_bounds=None
    else:
        require(args.dev_decision is None and args.dev_sha is None,'development accepts no held decision')
        source,wire_bytes=read_dev_only(map_file)
        gold,score_bytes=read_dev_only(gold_file)
        read_bounds={'source_prefix_bytes_read':wire_bytes,'scorer_prefix_bytes_read':score_bytes,'held_role_parsed_or_digested':False}
    require(len(source)==len(gold)==cfg['source_roles'][role],'admitted cohort size differs')
    entries=[]; grade=[]; bins=Counter(); active=0
    for i,(entry,actual) in enumerate(zip(source,gold,strict=True)):
        require(entry['id']==actual['id'] and actual['answer'] in ('A','B'),'invalid blind/scorer join')
        records,names=render(entry,tokenizer,cfg,labels)
        entries.extend({'id':i,**r} for r in records)
        for record in records:
            w=len(record['context']); bounds=cfg['bucket_ceilings']; bins[str(bounds[bisect_left(bounds,w)])]+=1
        require(len(records[0]['context'])-len(records[0]['keep'])==len(records[1]['context'])-len(records[1]['keep']),
                'mirror orientation changes removed background count')
        active+=any(len(row['keep'])<len(row['context']) for row in records)
        gender={'he':'masculine','him':'masculine','his':'masculine','she':'feminine','her':'feminine','hers':'feminine'}[names['Pronoun'].casefold()]
        grade.append({'id':i,'winner':actual['answer'],'pronoun_stratum':gender,'nearest':nearest_source(entry),
                      'scope_active':len(records[0]['keep'])<len(records[0]['context'])})
    require(len({r['id'] for r in source})==len(source)==len({r['normalized_title'] for r in gold}),'GAP normalized component repeated')
    args.output.mkdir(mode=0o700)
    for sub in ('reader-private','scorer-private'):
        (args.output/sub).mkdir(mode=0o700)
    wire=write(args.output/'reader-private/wire.json',{'study':cfg['study'],'role':role,'label_ids':labels,'rows':entries},sync=True)
    decoder=write(args.output/'scorer-private/labels.json',{'study':cfg['study'],'role':role,'rows':grade},sync=True)
    receipt={'study':cfg['study'],'role':role,'native_role':NATIVE[role],'rows':len(source),'presentations':len(entries),'label_ids':labels,
             'wire_sha256':wire,'scorer_sha256':decoder,'role_private_paths_separate':True,'max_ceiling':cfg['bucket_ceilings'][-1],
             'width_buckets':dict(bins),'context_control_active_cases':active,'source_pin':cfg['source_qualification_sha256'],
             'plan_sha256':digest(HERE/'plan.json'),'protocol_sha256':digest(HERE/'PROTOCOL.md'),'fixture':fixture,
             'limited_read':read_bounds,'dev_decision_sha256':args.dev_sha}
    print('GAP reader input receipt',write(args.output/'source-receipt.json',receipt,sync=True),role,len(source))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--role',required=True,choices=('dev','held'))
    for key in ('tokenizer','output','source-root'): parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--dev-decision',type=Path); parser.add_argument('--dev-sha')
    prepare(parser.parse_args())
