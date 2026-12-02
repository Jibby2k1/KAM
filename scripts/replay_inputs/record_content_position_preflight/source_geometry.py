"""Pure generated-replayable span, dependency, and crossed layout checks."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
import unicodedata


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def digest_key(salt, value):
    b=json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    return sha256(salt.encode()+b'\0'+b).hexdigest()


def terms(text):
    return tuple(re.findall(r'@(?:missing|entity)|\w+',unicodedata.normalize('NFKC', text).casefold()))


def source_span(text, cell):
    a,b=cell['start'],cell['end']
    require(type(a) is type(b) is int and 0<=a<=b<len(text),'Invalid publisher inclusive character span')
    piece=text[a:b+1]
    if 'text' in cell:
        require(type(cell['text']) is str and piece==cell['text'],'Publisher answer characters at given offsets differ')
    return a,b+1,piece


def lexical_occurrences(surface,needle):
    n=len(needle)
    return [i for i in range(len(surface)-n+1) if tuple(surface[i:i+n])==tuple(needle)]


def exact_query_targets(row, qa):
    text=row['passage']['text']
    require(qa['query'].count('@placeholder')==1,'Wrong original cloze marker count')
    entity={source_span(text,v) for v in row['passage']['entities']}
    gold={source_span(text,v) for v in qa['answers']}
    unique={terms(v[2]) for v in gold}
    require(gold and len(unique)==1 and all(len(key)>0 for key in unique) and gold<=entity,
            'Gold must be one normalized nonempty candidate with exact author spans')
    required=next(iter(unique))
    require(not lexical_occurrences(terms(qa['query']),required),'Original query contains the literal answer')
    matches={v for v in entity if terms(v[2])==required}
    canonical={}
    for a,b,word in sorted(entity):
        key=terms(word)
        if key:
            canonical.setdefault(key,word)
    return sorted(gold),sorted(matches),[canonical[k] for k in sorted(canonical)]


def annotated_template(query, entities):
    normalized=unicodedata.normalize('NFKC',query).casefold()
    names={unicodedata.normalize('NFKC',v).casefold() for v in entities if v}
    # Use the original casefold characters and a one-pass union so replacing a
    # name cannot change the treatment of later names or the fixed placeholder.
    names.discard('@missing')
    names.discard('@placeholder')
    if names:
        alternatives='|'.join(re.escape(v) for v in sorted(names,key=lambda s:(-len(s),s)))
        normalized=re.sub(r'(?<!\w)(?:'+alternatives+r')(?!\w)', ' @entity ',normalized)
    return frozenset(terms(normalized.replace('@placeholder',' @missing ')))


def article_shingles(text,width=5):
    source=terms(text)
    return frozenset(zip(*(source[i:] for i in range(width))))


def prefix_edges(features, numerator, denominator):
    """Exact Jaccard threshold graph via a common rare-first prefix order."""
    frequency=Counter(item for feature in features.values() for item in feature)
    order={k:i for i,k in enumerate(sorted(frequency,key=lambda t:(frequency[t],t)))}
    prefix_index=defaultdict(list)
    for key,v in sorted(features.items()):
        size=len(v)
        if not size:
            continue
        minimum=(numerator*size+denominator-1)//denominator
        prefix=sorted(v,key=order.__getitem__)[:size-minimum+1]
        for other in sorted({i for item in prefix for i in prefix_index[item]}):
            b=features[other]
            if denominator*min(size,len(b)) >= numerator*max(size,len(b)):
                overlap=len(v&b)
                if denominator*overlap>=numerator*(size+len(b)-overlap):
                    yield other,key
        for item in prefix:
            prefix_index[item].append(key)


def benchmark_groups(articles, query_members, queries, spec, article_exact=None, query_exact=None):
    """Group within the predeclared candidate pool, including transitive chains."""
    direct=list(articles)
    parent={r:r for r in direct}

    def root(r):
        while parent[r]!=r:
            parent[r]=parent[parent[r]]
            r=parent[r]
        return r

    def connect(x,y):
        a,b=sorted((root(x),root(y)))
        parent[b]=a

    for indexes,members in ((article_exact,{a:a for a in articles}),(query_exact,query_members)):
        by_hash={}
        for name,key in sorted((indexes or {}).items()):
            article=members[name]
            connect(article,by_hash.setdefault(key,article))
    for x,y in prefix_edges(articles,*spec['article_jaccard_threshold']):
        connect(x,y)
    for x,y in prefix_edges(queries,*spec['query_entity_template_jaccard_threshold']):
        connect(query_members[x],query_members[y])
    groups=defaultdict(list)
    for art in sorted(direct):
        groups[root(art)].append(art)
    by_role={'development':[],'held':[]}
    for g in sorted(groups.values()):
        seed=int(digest_key(spec['component_split_salt'],g),16)
        n,d=spec['development_fraction']
        role='development' if seed*d<n*2**256 else 'held'
        by_role[role].append(g)
    return by_role


def crossed_panels(frame,cue,sham,carrier,answer,radius,spec):
    """Test physical equal-width four-arm semantics on an already tokenized frame."""
    lim=spec['maximum_gold_subwords']
    width=spec['active_source_tokens']
    far,near=spec['far_slot_offset'],spec['near_slot_offset']
    n=len(cue)
    require(len(frame)==width and n==len(sham)==len(carrier)==2*radius+len(answer) and
            radius in spec['context_radius_predeclared'] and 0<len(answer)<=lim and far+n<near and near+n<=width,
            'Mismatch in the locked cue length and physical geometry')
    require(lexical_occurrences(cue,answer)==lexical_occurrences(sham,answer)==[radius] and
            not lexical_occurrences(carrier,answer) and len({tuple(cue),tuple(sham),tuple(carrier)})==3,
            'Literal answer offset and multiplicity must match both source conditions')
    rows={}
    for name,content in (('witness',cue),('sham',sham),('noop',carrier)):
        for place in ('far','near'):
            source=list(frame)
            source[far:far+n],source[near:near+n]=((content,carrier) if place=='far' else (carrier,content))
            at=far if place=='far' else near
            require(lexical_occurrences(source,answer)==([] if name=='noop' else [at+radius]),
                    'An extra literal answer crossed a seam or appeared in the common frame')
            rows[name,place]=source
        require(Counter(rows[name,'far'])==Counter(rows[name,'near']),'Moving a fixed payload changed the token multiset')
    require(rows['noop','far']==rows['noop','near'],'No-op position tag altered the physical prompt')
    return rows
