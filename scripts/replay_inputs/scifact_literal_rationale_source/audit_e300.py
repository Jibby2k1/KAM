"""Count exact original SciFact development geometry using three pinned members."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile
import unicodedata


ARCHIVE = (3_115_079, '11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be')
PROTOCOL = 'f833e3bed66a3f41cb7705cc035104bb512af7e339e340ba7156709d541d1a68'
TOKENIZER = 'c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78'
MEMBERS = {
    'corpus': (5183, 8307875, 'b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62'),
    'claims_train': (809, 175616, 'f4c8fa82d8bd0653a9cc8d61a6ea48c25eacea64e90af5dbf390ebb1b74372f0'),
    'claims_dev': (300, 65007, '86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217'),
}
STANCES = {'SUPPORT', 'CONTRADICT'}
WORD = re.compile(r'\w+')
CONTROLS = re.compile(r'[\x00-\x1f\x7f-\x9f\u2028\u2029]')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


@lru_cache(maxsize=65536)
def canon(text):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC', text).casefold()))


def line_ok(text):
    return type(text) is str and bool(canon(text)) and CONTROLS.search(text) is None


def native(path):
    require(path.stat().st_size == ARCHIVE[0] and digest(path.read_bytes()) == ARCHIVE[1], 'publisher archive failed exact pin')
    raw = {}
    with tarfile.open(path, mode='r:gz') as archive:
        for name, (count, size, pin) in MEMBERS.items():
            member = archive.getmember(f'data/{name}.jsonl')
            require(member.isfile() and member.size == size, 'unexpected member metadata')
            record = archive.extractfile(member)
            body = record.read(size + 1)
            require(len(body) == size and digest(body) == pin, 'unexpected member bytes')
            rows = [json.loads(line) for line in body.splitlines()]
            require(len(rows) == count, 'unexpected member denominator')
            raw[name] = rows
    docs={d['doc_id']:d for d in raw['corpus']}
    require(len(docs)==MEMBERS['corpus'][0], 'duplicate corpus ID')
    return docs, raw['claims_train'], raw['claims_dev']


def linked_docs(row):
    return set(row['cited_doc_ids']) | set(map(int, row['evidence']))


def source_signatures(row, docs):
    signatures = {('id', row['id']), ('claim', canon(row['claim']))}
    long_sentences = set()
    for doc_id in linked_docs(row):
        document = docs[doc_id]
        title = canon(document['title'])
        abstract = tuple(canon(sent) for sent in document['abstract'])
        signatures.add(('doc', doc_id))
        if title:
            signatures.add(('title', title))
        if any(abstract):
            signatures.add(('full', abstract))
        long_sentences.update(('sentence', sent) for sent in abstract if len(sent.split()) >= 8)
    return signatures, long_sentences


def partition(signatures):
    parents=list(range(len(signatures)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i=parents[i]
        return i

    earliest={}
    for i, record in enumerate(signatures):
        for item in record:
            left,right=sorted((root(i),root(earliest.setdefault(item,i))))
            parents[right]=left
    return [root(i) for i in range(len(signatures))]


def source_partition(docs, train, dev):
    records=[source_signatures(row,docs) for row in train+dev]
    base=[fields for fields,_ in records]
    strong=[fields|extra for fields,extra in records]
    train_base=set().union(*base[:len(train)])
    train_strong=set().union(*strong[:len(train)])
    direct=Counter(i[0] for row in strong[len(train):] for i in row & train_strong)
    direct_rows=Counter(i for row in strong[len(train):] for i in {value[0] for value in row & train_strong})
    out={}
    for name,values in [('doc_and_exact_claim',base),('include_long_exact_sentence',strong)]:
        groups=partition(values)
        train_groups=set(groups[:len(train)])
        dev_groups=groups[len(train):]
        clean={i for i,group in enumerate(dev_groups) if group not in train_groups}
        out[name]=(dev_groups,clean)
    return out,dict(sorted(direct.items())),dict(sorted(direct_rows.items())),sum(bool(row&train_base) for row in base[len(train):]),sum(bool(row&train_strong) for row in strong[len(train):])


def stance(row, docs):
    classes=set()
    for doc, rationales in row['evidence'].items():
        require(int(doc) in row['cited_doc_ids'] and rationales, 'invalid publisher evidence document')
        count=len(docs[int(doc)]['abstract'])
        groups=set()
        for rationale in rationales:
            label=rationale['label']
            indexes=rationale['sentences']
            require(label in STANCES and 1<=len(indexes)<=3 and all(type(i) is int and 0<=i<count for i in indexes),
                    'invalid publisher evidence stance or coordinate')
            indices=tuple(sorted(set(indexes)))
            require(len(indices)==len(indexes) and indices not in groups, 'duplicate publisher rationale coordinate or set')
            groups.add(indices)
            classes.add(label)
    require(len(classes)<=1, 'conflicting stance at claim scope')
    return next(iter(classes), 'NOINFO')


@dataclass(frozen=True)
class View:
    ids: tuple
    spans: dict


def encode_view(row, doc, omit, replacement, tokenize):
    text=f"Claim: {row['claim']}\nTitle: {doc['title']}"
    characters={}
    for i, original in enumerate(doc['abstract']):
        if i==omit:
            continue
        sentence=replacement.get(i,original)
        text+=f'\nSentence {i+1}: '
        start=len(text)
        text+=sentence
        characters[i]=(start,len(text))
    text += '\nVerdict:'
    ids,offsets=tokenize(text)
    spans={}
    for i,(start,end) in characters.items():
        matched=[j for j,(left,right) in enumerate(offsets) if left < end and start < right]
        if not matched or matched != list(range(matched[0], matched[-1] + 1)):
            continue
        left = offsets[matched[0]][0]
        right = offsets[matched[-1]][1]
        # A stock tokenizer token may include the resident field space or the final newline.
        # Neither can share an ordinal character with the changed slot.
        leading = left >= start or (left == start - 1 and text[left:start] == ' ')
        trailing = right <= end or (right == end + 1 and text[end:right] == '\n')
        if leading and trailing:
            spans[i] = matched[0], matched[-1] + 1
    return View(tuple(ids),spans)


def exact_replacement(base,new,slot):
    if slot not in base.spans or new.spans!=base.spans or len(base.ids)!=len(new.ids):
        return False
    start,end=base.spans[slot]
    return base.ids[:start]==new.ids[:start] and base.ids[end:]==new.ids[end:] and base.ids[start:end]!=new.ids[start:end]


def eligible(row,doc,only,tokenize):
    sentences=doc['abstract']
    if not all(map(line_ok,[row['claim'],doc['title'],*sentences])):
        return None
    original=encode_view(row,doc,None,{},tokenize)
    other=[j for j in range(len(sentences)) if j not in only and canon(sentences[j]) not in {canon(sentences[i]) for i in only}]
    words=list(map(canon,sentences))
    frequency=Counter(words)
    pair,shift,strict=set(),set(),set()
    candidate_slots,trips=0,0
    by_omit={}
    for i in only:
        if i not in original.spans:
            continue
        i0,i1=original.spans[i]
        for j in other:
            if j not in original.spans:
                continue
            j0,j1=original.spans[j]
            if i1-i0 != j1-j0:
                continue
            pair.add(i)
            candidate_slots+=1
            if abs(i-j)>2:
                continue
            shift.add(i)
            for k in other:
                if k==j or words[k]==words[j] or frequency[words[k]]!=1:
                    continue
                if k not in by_omit:
                    by_omit[k]=encode_view(row,doc,k,{},tokenize)
                base=by_omit[k]
                if i not in base.spans or j not in base.spans:
                    continue
                ai,bi=base.spans[i]
                aj,bj=base.spans[j]
                if bi-ai!=bj-aj:
                    continue
                witness=encode_view(row,doc,k,{i:sentences[k]},tokenize)
                sham=encode_view(row,doc,k,{j:sentences[k]},tokenize)
                if exact_replacement(base,witness,i) and exact_replacement(base,sham,j):
                    strict.add(i)
                    trips+=1
    return pair,shift,strict,candidate_slots,trips


def cohort(rows,groups,allow):
    return {'claims':len(allow),'stance_claims':dict(sorted(Counter(row[1] for i,row in enumerate(rows) if i in allow).items())),
            'source_components':len({groups[i] for i in allow}),
            'stance_components':{label:len({groups[i] for i in allow if rows[i][1]==label}) for label in ('SUPPORT','CONTRADICT','NOINFO')}}


def qualified(records,groups,allow):
    res={}
    for name,index in [('pair_common_width',2),('pair_ordinal_gap_le_2',3),('matched_literal_replacement',4)]:
        selected=[row for row in records if row[0] in allow and row[index]]
        identifiers={groups[row[0]] for row in selected}
        support={groups[row[0]] for row in selected if row[5]=='SUPPORT'}
        refute={groups[row[0]] for row in selected if row[5]=='CONTRADICT'}
        double=[row for row in selected if row[6]==2]
        both=len(support&refute)
        stratified=max(0,8-len(support-refute))+max(0,8-len(refute-support)) <= both
        res[name]={'claim_document_pairs':len(selected),'claims':len({row[0] for row in selected}),
                   'source_components':len(identifiers),'support_components':len(support),'contradict_components':len(refute),
                   'eight_per_stance_without_component_reuse':stratified,'two_sentence_components':len({groups[row[0]] for row in double}),
                   'two_sentence_claim_document_pairs':len(double),'two_sentence_pairs_with_both_member_removals':sum(len(row[index])==2 for row in double),
                   'sole_rationale_claim_document_pairs':sum(row[7] for row in selected)}
    return res


def audit(docs,train,dev,tokenize):
    groups,direct,direct_rows,any_base,any_strong=source_partition(docs,train,dev)
    full={i for i in range(len(dev))}
    denominator={}
    geometry=[]
    counts=Counter()
    lengths=Counter()
    alternatives=Counter()
    profile=[]
    for i,row in enumerate(dev):
        label=stance(row,docs)
        profile.append((row['id'],label))
        counts['claims_with_cited_document_unmarked_for_evidence']+=len(set(row['cited_doc_ids'])-set(map(int,row['evidence'])))>0
        counts['cited_claim_abstract_pairs_unmarked_for_evidence']+=len(set(row['cited_doc_ids'])-set(map(int,row['evidence'])))
        if not row['evidence']:
            continue
        for doc,rationales in row['evidence'].items():
            alternatives[f'{label}_rationale_sets_{len(rationales)}']+=1
            for rat in rationales:
                lengths[f'{label}_sentences_{len(rat["sentences"])}']+=1
            if len(rationales)!=1 or len(rationales[0]['sentences'])>2:
                continue
            only=rationales[0]['sentences']
            counts['single_one_or_two_sentence_claim_abstract_pairs']+=1
            counts['one_sentence_source_pairs' if len(only)==1 else 'two_sentence_source_pairs']+=1
            counts['sole_rationale_source_pairs']+=len(row['evidence'])==1
            if len(only)==2:
                counts['two_sentence_noncontiguous_groups']+=max(only)-min(only)>1
            found=eligible(row,docs[int(doc)],only,tokenize)
            if found is None:
                counts['nonrenderable_source_pairs']+=1
                continue
            pair,shift,strict,nearby,trips=found
            geometry.append((i,int(doc),pair,shift,strict,label,len(only),int(len(row['evidence'])==1)))
            counts['common_width_target_sham_choices']+=nearby
            counts['strict_matched_donor_assignment_choices']+=trips
    panels={}
    for name,(membership, allowed) in groups.items():
        denominator[name]={'all_development':cohort(profile,membership,full),'train_clean':cohort(profile,membership,allowed)}
        panels[name]={'all_development':qualified(geometry,membership,full),'train_clean':qualified(geometry,membership,allowed)}
    registered=panels['doc_and_exact_claim']['train_clean']['matched_literal_replacement']
    gate=registered['source_components']>=24 and registered['eight_per_stance_without_component_reuse'] and registered['two_sentence_components']>=6
    return {'claim_denominator':denominator,'direct_train_identity_hits_by_class':direct,'direct_train_claim_hits_by_class':direct_rows,
            'direct_train_claim_hits_any_primary_key':any_base,'direct_train_claim_hits_with_long_sentence_key':any_strong,
            'rationale_sizes':dict(sorted(lengths.items())),'rationale_sets_per_annotated_abstract':dict(sorted(alternatives.items())),
            'geometry_inputs':dict(sorted(counts.items())),'panels':panels,'primary_geometry_gate_passed':gate}


def main():
    p=ArgumentParser(description=__doc__)
    for name in ('archive','tokenizer','protocol','output'):
        p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args()
    require(digest(args.protocol.read_bytes())==PROTOCOL,'prospective protocol pin mismatch')
    require(args.tokenizer.stat().st_size<10_000_000 and digest(args.tokenizer.read_bytes())==TOKENIZER,'tokenizer pin mismatch')
    require(not args.output.exists(),'fresh output path required')
    import tokenizers
    require(tokenizers.__version__=='0.22.2','wrong tokenizer runtime')
    tokenizer=tokenizers.Tokenizer.from_file(str(args.tokenizer))

    @lru_cache(maxsize=8192)
    def tokenize(text):
        result=tokenizer.encode(text,add_special_tokens=False)
        return tuple(result.ids),tuple(result.offsets)

    docs,train,dev=native(args.archive)
    out=audit(docs,train,dev,tokenize)
    out.update({'protocol_sha256':PROTOCOL,'publisher_archive_sha256':ARCHIVE[1],'tokenizer_sha256':TOKENIZER,
                'publisher_member_sha256':{k:v[2] for k,v in MEMBERS.items()},'publisher_corpus_abstracts':len(docs),
                'publisher_train_claims':len(train),'publisher_development_claims':len(dev),
                'publisher_test_payload_opened':False,'new_source_objects_downloaded':0,
                'historical_development_outcome_exposure_claims':300,'model_runs':0})
    with args.output.open('x') as dest:
        dest.write(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
