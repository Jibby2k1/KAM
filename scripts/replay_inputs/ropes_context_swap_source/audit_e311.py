"""Audit exact ROPES native context swaps without a model or any test data."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import tarfile
import unicodedata
from zipfile import ZipFile


PINS = {
    'archive': ('ba26329832f84d8c2660de1120a1d7ff086cdf8580eabeebd721c092020763e2', 3_395_072),
    'sciq': ('7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c', 2_821_345),
    'openbook': ('77f6e3877791aeef1c9ff28f55fd66c606f5431d0fdc70ba48d5aeee2b4e9fc1', 116_962),
    'eqasc': ('515a34a92c4e69d54939d4b1c3c07fd17eb319d42b7cd0daf7fcfe81f372df8b', 43_165_604),
    'tokenizer': ('c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78', 9_084_490),
    'protocol': ('f913e3a4b7db1f1d927aa17690af9b755427e7a29d020633cbfb3ed510007cf1', None),
}
MEMBERS = {
    'train': ('ropes-train-dev-v1.0/train-v1.0.json', 2_966_204,
              '7b6e907c152da8376e33d206e0d219b5619685aeb8a7c3cff26cd15bbf1cb3df', 1412, 10924),
    'dev': ('ropes-train-dev-v1.0/dev-v1.0.json', 416_536,
            '8f4566fc07769ecf2fa8c21927a1b63281cff562393a1ad674a31beee3f29665', 203, 1688),
}
WORD = re.compile(r'\w+')
SENTENCES = re.compile(r'(?<=[.!?])\s+')
KEY_COLON = re.compile(rb'[ \t\r\n]*:')
TOKENS = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\[\s\S])*"|[][{}:]')


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def checked(path, kind):
    expected,size=PINS[kind]
    require(0<path.stat().st_size<=50_000_000 and (size is None or path.stat().st_size==size),f'{kind} bytes outside pin')
    value=path.read_bytes()
    require(digest(value)==expected,f'{kind} SHA outside pin')
    return value


def canon(text):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC',text).casefold()))


def text_key(text):
    return digest(canon(text).encode())


def words(text):
    return tuple(canon(text).split())


def projected_json(raw, forbidden):
    """Retain author frames while removing unwanted values prior to JSON decode."""
    bag=[]
    end=0
    tokens=iter(TOKENS.finditer(raw))
    count=0
    for token in tokens:
        if token.group() not in forbidden or KEY_COLON.match(raw,token.end()) is None:
            continue
        colon=next(tokens)
        require(colon.group()==b':','forbidden key outside publisher object property shape')
        begin=next(tokens)
        start_value=begin.group()
        if start_value.startswith(b'"'):
            value=begin
            surrogate=b'""'
        else:
            require(start_value in (b'[',b'{'),'unexpected author annotation value shape')
            stack=[b']' if start_value==b'[' else b'}']
            for value in tokens:
                v=value.group()
                if v in (b'[',b'{'):
                    stack.append({b'[':b']',b'{':b'}'}[v])
                elif v in (b']',b'}'):
                    require(stack and stack.pop()==v,'unmatched omitted JSON frame')
                    if not stack:
                        break
            require(not stack,'unterminated omitted JSON frame')
            surrogate=b'[]' if start_value==b'[' else b'{}'
        bag.extend((raw[end:begin.start()],surrogate))
        end=value.end()
        count+=1
    bag.append(raw[end:])
    return json.loads(b''.join(bag)),count


@dataclass(frozen=True)
class Case:
    id:str
    question:str
    background:str
    situation:str
    gold:tuple[str,...]
    source_id:str|None=None


def read_archive(path):
    checked(path,'archive')
    all_roles={}; meta={}
    with tarfile.open(path,mode='r:*') as archive:
        allowed={'ropes-train-dev-v1.0',*(m[0] for m in MEMBERS.values()),
                 'ropes-train-dev-v1.0/._.DS_Store','ropes-train-dev-v1.0/.DS_Store','ropes-train-dev-v1.0/README.txt'}
        require(len(archive.getmembers())==len(allowed) and set(archive.getnames())==allowed,'unexpected archive role inventory')
        for name,(member,size,pin,nparas,nrows) in MEMBERS.items():
            info=archive.getmember(member)
            require(info.isfile() and info.size==size and size<22*(1<<20),'archive role member metadata changed')
            body=archive.extractfile(info).read(size+1)
            require(digest(body)==pin,'source member identity differs')
            payload,omitted=projected_json(body,{b'"answers"'}) if name=='train' else (json.loads(body),0)
            require(len(payload['data'])==1 and set(payload)=={'data','version'},'released source envelope changed')
            article=payload['data'][0]
            require(set(article)=={'title','paragraphs'} and len(article['paragraphs'])==nparas,'author paragraph geometry differs')
            rows=[]
            for para in article['paragraphs']:
                require(set(para)=={'background','situation','qas'},'author source metadata shape differs')
                for qa in para['qas']:
                    require(set(qa)=={'id','question','answers'} and isinstance(qa['id'],str),'author question schema differs')
                    labels=tuple(x['text'] for x in qa['answers']) if name=='dev' else ()
                    rows.append(Case(qa['id'],qa['question'],para['background'],para['situation'],labels))
            require(len(rows)==len({row.id for row in rows})==nrows,'publisher question identity or size differs')
            require(omitted==(nrows if name=='train' else 0),'train answers were not all omitted')
            meta[name]={'member_bytes':size,'member_sha256':pin,'publisher_paragraphs':nparas,'publisher_qa_rows':nrows,
                        'one_outer_collection_container':True,'inner_article_or_citing_source_ids_present':False,
                        'training_answer_frames_omitted_before_decoder':omitted}
            all_roles[name]=rows
    return all_roles,meta


def sentence_hashes(text):
    return {text_key(sentence) for sentence in SENTENCES.split(text) if len(words(sentence))>=8}


def previous_sciq(path):
    checked(path,'sciq')
    stems,facts=set(),set()
    with ZipFile(path) as archive:
        for role,count in (('train',11679),('valid',1000),('test',1000)):
            key=f'SciQ dataset-2 3/{role}.json'
            require(0<archive.getinfo(key).file_size<15_000_000,'SciQ prior source size differs')
            payload,n=projected_json(archive.read(key),{b'"correct_answer"',b'"distractor1"',b'"distractor2"',b'"distractor3"'})
            require(len(payload)==count and n==count*4,'SciQ prior role size or answer projection differs')
            for row in payload:
                stems.add(text_key(row['question']))
                paragraph=row['support']
                if canon(paragraph):
                    facts.add(text_key(paragraph)); facts.update(sentence_hashes(paragraph))
    return stems,facts


def previous_openbook(path):
    payload=json.loads(checked(path,'openbook'))
    require(payload['scope']=='E252 official dev/test plus all E264 reviewer clues' and
            payload['scheme']=='nfkc-casefold-word-sequence-sha256-v1','OpenBookQA prior key scheme differs')
    return set(payload['question_stem_sha256']),set(payload['fact_sha256'])


def previous_eqasc(path):
    corpus,n=projected_json(checked(path,'eqasc'),{b'"turk_label"',b'"answerKey"'})
    require(len(corpus)==926 and n==926+9190,'eQASC authorized role or annotation projection differs')
    stems,facts=set(),set()
    for row in corpus:
        stems.add(text_key(row['question']['stem']))
        parts={row['fact1'],row['fact2']}
        parts.update(source['text'] for choice in row['question']['choices'] for chain in choice['chains'] for source in chain[:2])
        for value in parts:
            if canon(value):
                facts.add(text_key(value)); facts.update(sentence_hashes(value))
    return stems,facts


def row_keys(row,include_question):
    identities={('qa_identity',row.id),('background',canon(row.background)),('situation',canon(row.situation))}
    if include_question:
        identities.add(('question',canon(row.question)))
    if row.source_id:
        identities.add(('author_source',row.source_id))
    return {key for key in identities if key[1]}


def partition(rows,include_question):
    parents=list(range(len(rows)))
    bindings={}
    signatures=[row_keys(row,include_question) for row in rows]

    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i

    for i,keys in enumerate(signatures):
        for key in keys:
            a,b=sorted((root(i),root(bindings.setdefault(key,i))))
            parents[b]=a
    roots=[root(i) for i in range(len(rows))]
    unions=defaultdict(set)
    for group,keys in zip(roots,signatures,strict=True):
        unions[group].update(keys)
    roles={}
    for group,keys in unions.items():
        commitment=digest(json.dumps(sorted(keys),ensure_ascii=False,separators=(',',':')).encode())
        salt=sha256(f'kam-e311-role-v1/{commitment}'.encode()).digest()
        roles[group]='calibration' if int.from_bytes(salt[:8],'big')%3==0 else 'held'
    return roots,roles


def cross_scope(records,keysets):
    stems,facts=keysets
    universe=stems|facts
    stem=set(); paragraph=set(); sentence=set()
    for i,row in enumerate(records):
        if text_key(row.question) in universe:
            stem.add(i)
        contexts=(row.background,row.situation)
        if any(text_key(t) in universe for t in contexts):
            paragraph.add(i)
        if any(sentence_hashes(t)&facts for t in contexts):
            sentence.add(i)
    return stem|paragraph|sentence,{'direct_question_identity_hits':len(stem),'direct_complete_context_hits':len(paragraph),
           'direct_eight_word_context_sentence_hits':len(sentence),'union_development_rows':len(stem|paragraph|sentence)}


def extracted_gold(row):
    normalized={words(value) for value in row.gold}
    if len(normalized)!=1 or not next(iter(normalized)):
        return None
    return min(row.gold),next(iter(normalized))


def locations(text,phrase):
    src=words(text)
    return [i for i in range(len(src)-len(phrase)+1) if src[i:i+len(phrase)]==phrase]


def answer_geometry(left,right,ga,gb):
    if locations(' '.join(ga),gb) or locations(' '.join(gb),ga):
        return False
    frozen=[]
    for row in (left,right):
        if any(locations(field,answer) for field in (row.question,row.background) for answer in (ga,gb)):
            return False
        a,b=(locations(row.situation,answer) for answer in (ga,gb))
        if len(a)!=1 or len(b)!=1 or not (a[0]+len(ga)<=b[0] or b[0]+len(gb)<=a[0]):
            return False
        frozen.append((a[0],b[0]))
    return frozen[0]==frozen[1]


def rendering(case,variable,choice):
    prefix=''
    for field,label in (('background','Background'),('situation','Situation'),('question','Question')):
        prefix+=f'{label}: '
        value=getattr(case,field)
        if field==variable:
            intervals=(len(prefix),len(prefix)+len(value))
        prefix+=value+'\n'
    return prefix+f'A. {choice[0]}\nB. {choice[1]}\nAnswer:',intervals


def token_geometry(left,right,variable,options,tokenize):
    for choice in (options,options[::-1]):
        measurements=[]
        for case in (left,right):
            text,(lo,hi)=rendering(case,variable,choice)
            ids,offsets=tokenize(text)
            touches=[i for i,(a,b) in enumerate(offsets) if a<hi and lo<b]
            if not touches or max(touches)-min(touches)+1!=len(touches) or len(ids)>2048:
                return False
            first,last=min(touches),max(touches)
            head=text[offsets[first][0]:lo]
            tail=text[hi:offsets[last][1]]
            if head not in ('',' ') or tail not in ('','\n'):
                return False
            measurements.append((first,last,len(ids),ids[:first],ids[last+1:]))
        if measurements[0]!=measurements[1]:
            return False
    return True


def lanes(records,tokenize):
    result={}
    for label,active in (('fixed_background','situation'),('fixed_situation','background')):
        fixed='background' if active=='situation' else 'situation'
        by_key=defaultdict(list)
        for i,row in enumerate(records):
            if all(canon(getattr(row,field)) for field in ('question','background','situation')):
                by_key[row.question,getattr(row,fixed)].append(i)
        stages={k:[] for k in ('literal_opposite_gold','answer_echo_and_position_matched','strict_shape')}
        counts=Counter()
        for group in by_key.values():
            for i,j in combinations(group,2):
                left,right=records[i],records[j]
                if canon(getattr(left,active))==canon(getattr(right,active)):
                    counts['variable_field_unchanged']+=1
                    continue
                counts['same_question_fixed_field_different_variable_candidates']+=1
                a,b=extracted_gold(left),extracted_gold(right)
                if a is None or b is None:
                    counts['ambiguous_or_empty_gold_pair']+=1
                    continue
                if a[1]==b[1]:
                    counts['same_normalized_gold_pair']+=1
                    continue
                stages['literal_opposite_gold'].append((i,j))
                if not answer_geometry(left,right,a[1],b[1]):
                    continue
                stages['answer_echo_and_position_matched'].append((i,j))
                options=(a[0],b[0])
                if token_geometry(left,right,active,options,tokenize):
                    stages['strict_shape'].append((i,j))
        result[label]=(stages,counts)
    return result


def audit(roles,prior,tokenize):
    train,dev=roles['train'],roles['dev']
    comparison={source:cross_scope(dev,keys) for source,keys in prior.items()}
    previous=set().union(*(item[0] for item in comparison.values()))
    n=len(train)
    panels=lanes(dev,tokenize)
    result={'scoped_prior_exact_collisions':{source:rec[1] for source,rec in comparison.items()},'graphs':{}}
    for include_q in (True,False):
        ids,phase=partition(train+dev,include_q)
        training=set(ids[:n])
        dev_ids=ids[n:]
        dev_component=set(dev_ids)
        prior_ids={dev_ids[i] for i in previous}
        fixed_groups=dev_component-training-prior_ids
        def view(pairs,graph,scope=None):
            qualified=[(a,b) for a,b in pairs if scope is None or (graph[a] in scope and graph[b] in scope)]
            groups={graph[i] for p in qualified for i in p}
            return {'qualifying_pairs':len(qualified),'distinct_qa_rows':len({i for p in qualified for i in p}),
                    'source_components':len(groups),'components_by_phase':{label:sum(phase[g]==label for g in groups)
                             for label in ('calibration','held')},'pairs_spanning_multiple_graph_components':
                             sum(graph[a]!=graph[b] for a,b in qualified)}
        r={'components_with_development_rows':len(dev_component),'rows_in_largest_development_component':max(Counter(dev_ids).values()),
           'development_components_touching_train':len(dev_component&training),'development_components_touching_prior_scoped_corpora':len(prior_ids),
           'exact_clean_development_components':len(fixed_groups),'exact_clean_development_rows':sum(g in fixed_groups for g in dev_ids), 'lanes':{}}
        for lane,(stages,counts) in panels.items():
            r['lanes'][lane]={'unfiltered_pair_topology':dict(sorted(counts.items())),
                            'all_development':{name:view(rows,dev_ids) for name,rows in stages.items()},
                            'train_and_prior_clean':{name:view(rows,dev_ids,fixed_groups) for name,rows in stages.items()}}
        result['graphs']['primary_question_and_context' if include_q else 'context_only_sensitivity']=r
    strict=result['graphs']['primary_question_and_context']['lanes']
    result['proposed_role_capacity_gate_by_lane']={key:(values['train_and_prior_clean']['strict_shape']['components_by_phase']['calibration']>=24 and
                                                       values['train_and_prior_clean']['strict_shape']['components_by_phase']['held']>=72)
                                                  for key,values in strict.items()}
    return result


def main():
    parser=ArgumentParser(description=__doc__)
    for name in (*PINS,'output'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    require(not a.output.exists(),'expected fresh census output')
    for kind in ('protocol','tokenizer'):
        checked(getattr(a,kind),kind)
    import tokenizers
    require(tokenizers.__version__=='0.22.2','wrong tokenizer runtime')
    t=tokenizers.Tokenizer.from_file(str(a.tokenizer))
    def encode(s):
        out=t.encode(s,add_special_tokens=False)
        return out.ids,out.offsets
    roles,meta=read_archive(a.archive)
    source={'SciQ':previous_sciq(a.sciq),'OpenBookQA':previous_openbook(a.openbook),'eQASC':previous_eqasc(a.eqasc)}
    result=audit(roles,source,encode)
    result.update({'source_members':meta,'artifact_sha256':{k:v[0] for k,v in PINS.items()},'publisher_development_qa_rows':len(roles['dev']),
                   'original_dev_single_nonempty_gold_rows':sum(extracted_gold(row) is not None for row in roles['dev']),
                   'test_archive_or_member_opened':False,'train_answer_values_decoded':False,
                   'generated_or_native_model_scores_read':False,'inputs_are_local_author_source_only':True})
    with a.output.open('x') as dest:
        dest.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
