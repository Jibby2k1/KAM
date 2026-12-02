"""Read only the exact development triples and count LitBank speaker/sham geometry."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate
import json
from pathlib import Path
import re
import unicodedata

from freeze_roster import PROTOCOL, digest, exact, write
from source_transport import ROSTER, require


CAPTURE="5c86e46590d8e6a50d7a615792e36f224372fa956cde984570b46c50955e2b89"
TOKENIZER="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
VERBS=frozenset('said asked replied answered cried shouted exclaimed whispered murmured added remarked called muttered continued returned demanded'.split())
CLAUSE_BREAK=frozenset(('.', '?', '!', ';'))
OUTCOMES=('positive_annotation_and_aligned_carrier','valid_speaker_cluster','named_gold_with_local_speech_verb',
          'distinct_annotated_foil','non_speaker_sham_candidate',
          'valid_equal_width_bin_in_both_layouts')
KEY_SALT='kam-e223-mechanical-source-coordinates-v1'
ASCII_SPACE=re.compile(r'\s+')


@dataclass(frozen=True)
class Span:
    start: int
    stop: int
    first_sentence: int
    last_sentence: int
    text: str


@dataclass(frozen=True)
class Mention:
    span: Span
    entity: str
    category: str
    form: str


@dataclass(frozen=True)
class Quote:
    span: Span
    speaker: str


class Carrier:
    def __init__(self,raw):
        self.sentences=tuple(tuple(x.split()) for x in raw.decode('utf-8').splitlines())
        require(bool(self.sentences) and all(self.sentences),'Unexpected empty publisher sentence row')
        self.tokens=tuple(word for sentence in self.sentences for word in sentence)
        self.index=tuple(accumulate((0,*(len(s) for s in self.sentences))))
        self.lower=tuple(x.casefold() for x in self.tokens)

    def span(self,r):
        a,b,c,d=map(int,r[2:6])
        require(0<=a<=c<len(self.sentences) and 0<=b<len(self.sentences[a]) and 0<=d<len(self.sentences[c]),
                'Publisher sentence/token coordinate outside exact carrier')
        start,stop=self.index[a]+b,self.index[c]+d+1
        require(start<stop and self.tokens[start:stop]==tuple(r[6].split()),'Flattened exact literal span differs')
        alternate=(self.sentences[a][b:d+1] if a==c else
                   self.sentences[a][b:]+tuple(t for line in self.sentences[a+1:c] for t in line)+self.sentences[c][:d+1])
        require(alternate==self.tokens[start:stop],'Independent sentence assembly disagrees')
        return Span(start,stop,a,c,' '.join(alternate))


def rows(raw):
    rows=[r.split('\t') for r in raw.decode('utf-8').splitlines() if r.strip()]
    require(bool(rows),'Unexpected empty annotation body')
    return rows


def parse(source):
    carrier=Carrier(source['carrier'])
    qr,cr=(rows(source[k]) for k in ('quotes','coreference'))
    q_spans={}; links={}; ref={}; coref={}; relations=Counter()
    for r in qr:
        if r[0]=='QUOTE' and len(r)==7:
            require(r[1] not in q_spans,'A speaker quotation ID has multiple spans')
            q_spans[r[1]]=carrier.span(r)
        elif r[0]=='ATTRIB' and len(r)==3:
            require(r[1] not in links,'A quotation has multiple published speakers')
            links[r[1]]=r[2]
        else:
            raise ValueError('Unrecognized official quotation TSV row')
    for r in cr:
        if r[0]=='MENTION' and len(r)==9:
            require(r[1] not in ref,'Duplicated official mention ID')
            ref[r[1]]=(carrier.span(r),r[7],r[8])
        elif r[0]=='COREF' and len(r)==3:
            require(r[1] not in coref,'Single mention mapped to multiple identity groups')
            coref[r[1]]=r[2]
        elif r[0] in ('APPOS','COP') and len(r)==3:
            relations[r[0]]+=1
        else:
            raise ValueError('Unrecognized official coreference TSV row')
    require(set(q_spans)==set(links) and set(coref)<=set(ref) and set(links.values())<=set(coref.values()),
            'Quote attribution namespace does not match the author identity links')
    quotes=[Quote(span,links[key]) for key,span in q_spans.items()]
    mentions=[Mention(span,coref[key],cat,form) for key,(span,cat,form) in ref.items() if key in coref]
    return carrier,quotes,mentions,{'quotes':len(quotes),'resolved_quote_speakers':len(links),
                                   'exact_mentions':len(ref),'identity_mentions':len(coref)}


def norm_name(t):
    return ASCII_SPACE.sub(' ',unicodedata.normalize('NFKC',t).casefold()).strip()


def ordinary_name(text):
    return bool(text) and all(w and all(t.isalpha() for t in re.split(r"[-'’]",w)) for w in text.split())


def overlaps(a,b):
    return a.start<b.stop and b.start<a.stop


def side(a,q):
    return -1 if a.stop<=q.start else 1 if a.start>=q.stop else 0


def adverb_or_comma(token):
    return token==',' or token.isalpha() and (token.endswith('ly') or token in ('again','then','now','still','at','once'))


def reporting(carrier,q,m,all_quotes):
    a=m.span
    s=side(a,q.span)
    if s==0 or a.first_sentence!=a.last_sentence:
        return ()
    distance=q.span.start-a.stop if s<0 else a.start-q.span.stop
    if distance>32:
        return ()
    l,r=carrier.index[a.first_sentence:a.first_sentence+2]
    hits=[]
    for i in range(max(l,a.start-3),min(r,a.stop+3)):
        if a.start<=i<a.stop or carrier.lower[i] not in VERBS or (s<0 and i>=q.span.start) or (s>0 and i<q.span.stop):
            continue
        gap=carrier.lower[i+1:a.start] if i<a.start else carrier.lower[a.stop:i]
        if len(gap)>2 or not all(adverb_or_comma(t) for t in gap):
            continue
        first,last=min(a.start,i),max(a.stop,i+1)
        bridge=(first,q.span.start) if s<0 else (q.span.stop,last)
        if any(t in CLAUSE_BREAK for t in carrier.tokens[bridge[0]:bridge[1]]):
            continue
        if any(x is not q and x.span.start<bridge[1] and bridge[0]<x.span.stop for x in all_quotes):
            continue
        hits.append((i,bridge))
    return tuple(hits)


def key_payload(tok,value,ids,offsets,span):
    start,end=span
    hits=[i for i,(a,b) in enumerate(offsets) if a<end and start<b and a<b]
    if not hits or len(hits)>8 or hits!=list(range(hits[0],hits[-1]+1)):
        return None
    a,b=hits[0],hits[-1]+1
    x,y=(tok.decode(ids[:j],skip_special_tokens=False) for j in (a,b))
    if not value.startswith(x) or not value.startswith(y) or not y.startswith(x):
        return None
    if len(x)>start or len(y)<end or value[len(x):start].strip() or value[end:len(y)].strip():
        return None
    if y[len(x):].strip()!=value[start:end].strip():
        return None
    return tuple(hits)


def render(tok, carrier, q, truth, foil, sham, left, right, flip):
    low,high=carrier.index[left],carrier.index[right+1]
    local=carrier.tokens[low:high]
    here=[]; start=[]; stop=[]; length=0

    def piece(text):
        nonlocal length
        here.append(text)
        length+=len(text)

    piece('Passage:\n')
    for i,word in enumerate(local,low):
        if i!=low:
            piece(' ')
        if i==q.span.start:
            piece('[QUOTE] ')
        start.append(length)
        piece(word)
        stop.append(length)
        if i+1==q.span.stop:
            piece(' [/QUOTE]')
    a,b=(foil.span.text,truth.span.text) if flip else (truth.span.text,foil.span.text)
    piece(f'\nWho said the marked quotation?\nA. {a}\nB. {b}\nAnswer:')
    value=''.join(here)
    code=tok.encode(value,add_special_tokens=False)
    ids=code.ids
    if len(ids)+1>512 or 128>len(ids)+1:
        return None,len(ids)+1
    if tok.decode(ids,skip_special_tokens=False)!=value or not all(
            tok.encode(value+s,add_special_tokens=False).ids==ids+[label] for s,label in ((' A',362),(' B',426))):
        return None,len(ids)+1
    marks=lambda sp:(start[sp.start-low],stop[sp.stop-low-1])
    good=key_payload(tok,value,ids,code.offsets,marks(truth.span))
    other=key_payload(tok,value,ids,code.offsets,marks(sham.span))
    if good is None or other is None or set(good)&set(other) or len(good)!=len(other):
        return None,len(ids)+1
    at=len(ids)-1
    d=(at-max(good),at-max(other))
    if min(d)<=0 or d[0]//16!=d[1]//16:
        return None,len(ids)+1
    return {'carrier':value,'target':list(marks(q.span)),'truth_chars':list(marks(truth.span)),
            'sham_chars':list(marks(sham.span)),'candidates':[a,b],'answer_slot':int(flip),
            'true_keys':list(good),'sham_keys':list(other),'d':d,'physical_tokens_with_choice':len(ids)+1},len(ids)+1


def word_regex(name):
    return re.compile(r'(?<!\w)'+re.escape(norm_name(name))+r'(?!\w)')


def only_gold_support(carrier,truth,quote,other_gold,left,right,actual_pattern):
    begin,end=carrier.index[left],carrier.index[right+1]
    if any(m!=truth and begin<m.span.stop and m.span.start<end for m in other_gold):
        return False
    literal=norm_name(' '.join(carrier.tokens[begin:end]))
    return len(list(actual_pattern.finditer(literal)))==1 and not actual_pattern.search(norm_name(quote.span.text))


def matched_window(tok,carrier,quote,truth,foil,sham,other_gold):
    allspans=(quote.span,truth.span,foil.span,sham.span)
    left,right=min(x.first_sentence for x in allspans),max(x.last_sentence for x in allspans)
    gold_rx=word_regex(truth.span.text)
    foil_rx=word_regex(foil.span.text)
    if foil_rx.search(norm_name(quote.span.text)):
        return None
    ordinal=0
    while only_gold_support(carrier,truth,quote,other_gold,left,right,gold_rx):
        a,count=render(tok,carrier,quote,truth,foil,sham,left,right,False)
        if a is not None:
            b,_=render(tok,carrier,quote,truth,foil,sham,left,right,True)
            if b is not None and a['d']==b['d'] and a['true_keys']==b['true_keys'] and a['sham_keys']==b['sham_keys']:
                return a,b
        if count>=128:
            return None
        if left>0 and (ordinal%2==0 or right+1==len(carrier.sentences)):
            left-=1
        elif right+1<len(carrier.sentences):
            right+=1
        else:
            return None
        ordinal+=1
    return None


def census(tok,carrier,quotes,mentions):
    named=[m for m in mentions if m.category=='PER' and m.form=='PROP' and ordinary_name(m.span.text)]
    people=[m for m in mentions if m.category=='PER']
    by_entity=defaultdict(list)
    surface=defaultdict(set)
    for m in named:
        by_entity[m.entity].append(m)
        surface[norm_name(m.span.text)].add(m.entity)
    counts=Counter()
    witnesses=[]
    counts[OUTCOMES[0]]=len(quotes)
    counts[OUTCOMES[1]]=sum(q.speaker in {m.entity for m in mentions} for q in quotes)
    distal_pregeometry=0
    for q in quotes:
        clipped=[]
        support_candidates=by_entity[q.speaker]
        distant_name=any(side(m.span,q.span) < 0 and q.span.start-m.span.stop>=32 for m in support_candidates)
        distal_pregeometry += distant_name and any(m.entity==q.speaker and m.form=='PRON' and reporting(carrier,q,m,quotes) for m in mentions)
        for truth in support_candidates:
            if len(surface[norm_name(truth.span.text)])!=1:
                continue
            for _,fragment in reporting(carrier,q,truth,quotes):
                clipped.append((truth,fragment))
        if not clipped:
            continue
        counts[OUTCOMES[2]]+=1
        has_foil=has_sham=qualified=False
        for truth,fragment in clipped:
            direct=[]
            for foil in named:
                x,y=norm_name(truth.span.text),norm_name(foil.span.text)
                if foil.entity!=q.speaker and not overlaps(foil.span,q.span) and y not in x and x not in y and len(surface[y])==1:
                    direct.append(foil)
            has_foil|=bool(direct)
            if not direct:
                continue
            shams=[s for s in people if s.entity!=q.speaker and side(s.span,q.span)==side(truth.span,q.span)
                   and not overlaps(truth.span,s.span) and not (s.span.start<fragment[1] and fragment[0]<s.span.stop)]
            has_sham|=bool(shams)
            for foil in direct:
                neat=[]
                for sham in shams:
                    answer=matched_window(tok,carrier,q,truth,foil,sham,support_candidates)
                    if answer is not None:
                        key=digest(f'{KEY_SALT}:{q.span.start}:{q.span.stop}:{truth.span.start}:{foil.span.start}:{sham.span.start}'.encode())
                        diff=abs(answer[0]['d'][0]-answer[0]['d'][1])
                        neat.append((diff,key,answer,sham.entity==foil.entity))
                if neat:
                    _,key,ans,foil_sham=min(neat,key=lambda x:x[:2])
                    witnesses.append((key,ans,foil_sham))
                    qualified=True
        counts[OUTCOMES[3]]+=has_foil
        counts[OUTCOMES[4]]+=has_sham
        counts[OUTCOMES[5]]+=qualified
    chosen=min(witnesses,key=lambda x:x[0]) if witnesses else None
    return counts,chosen,distal_pregeometry


def audit(args):
    from tokenizers import Tokenizer

    source=json.loads(exact(args.source/'capture-receipt.json',CAPTURE))
    require(source['held_annotation_opened'] is False and source['roster_receipt_sha256']==ROSTER and source['work_triples']==10,
            'Only pinned development triples are admissible')
    index=json.loads(exact(args.source/'development-body-index-private.json',source['development_body_index_private_sha256']))
    exact(args.tokenizer,TOKENIZER)
    tok=Tokenizer.from_file(str(args.tokenizer))
    require([tok.encode(s,add_special_tokens=False).ids for s in (' A',' B')]==[[362],[426]],'Changed answer tokens')
    total=Counter(); attr=Counter(); work=Counter(); failures=Counter(); admitted=[]; distal=0
    for i,item in enumerate(index['bodies']):
        require(set(item)=={'quotes','carrier','coreference'},'Invalid exact development bundle')
        blobs={k:exact(args.source/v['private_filename'],v['body_sha256']) for k,v in item.items()}
        carrier,quotes,mentions,observed=parse(blobs)
        attr.update(observed)
        counts,hit,distal_count=census(tok,carrier,quotes,mentions)
        total.update(counts)
        distal+=distal_count
        for k in OUTCOMES:
            work[k]+=counts[k]>0
        if hit is not None:
            key,ans,foil_sham=hit
            admitted.append({'opaque_case_sha256':key,'family_index_private':i,'mirrored':ans,'sham_equals_foil':foil_sham})
        else:
            failures[next(k for k in OUTCOMES if not counts[k])]+=1
    require(len(index['bodies'])==source['work_triples'] and attr['quotes']==attr['resolved_quote_speakers'],
            'Exact publisher annotation denominator incomplete')
    args.output.mkdir(mode=0o700)
    ready=len(admitted)>=8
    private=None
    if ready:
        private=write(args.output/'development-mechanical-packets-private.json',{'admitted':admitted})
    receipt={'study':'kam-e223-development-geometry-v1','status':'mechanical-floor-passed-awaiting-blind-source-review' if ready else 'stop-below-development-mechanical-floor',
             'roster_receipt_sha256':ROSTER,'source_capture_receipt_sha256':CAPTURE,'protocol_sha256':PROTOCOL,
             'annotation_counts':dict(attr),'case_quote_counts_by_exact_preparation_checkpoint':{k:total[k] for k in OUTCOMES},
             'author_family_counts_by_exact_preparation_checkpoint':{k:work[k] for k in OUTCOMES},
             'mechanical_first_failure_work_counts':dict(failures),'diagnostic_distal_quote_count_before_sham_geometry':distal,
             'empty_annotated_quotation_work_count':2,'development_work_denominator':12,'minimum_geometry_works':8,
             'valid_mechanical_author_families':len(admitted),'held_opened':False,'human_packets_created':False,
             'private_mechanical_review_input_sha256':private,'development_publisher_labels_opened_for_source_geometry':True,
             'model_or_model_evaluation_outcomes_opened':False,
             'historical_unresolved_author_count':131,'no_original_prose_used':True,'native_passages_labels_or_author_ids_disclosed':False,
             'same_position_equal_key_geometry_uses_exact_mirrored_layouts':True,'tool_sha256':digest(Path(__file__).read_bytes())}
    print(write(args.output/'development-geometry.json',receipt))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('source','tokenizer','output'):
        p.add_argument('--'+name,type=Path,required=True)
    audit(p.parse_args())
