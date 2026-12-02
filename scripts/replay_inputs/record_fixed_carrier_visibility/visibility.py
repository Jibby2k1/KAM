"""Pure E245 native geometry and fixed-carrier mask operations."""
from hashlib import sha256
import json
import re
import unicodedata

from native_render import Article
from source_geometry import digest_key, exact_query_targets, lexical_occurrences, require, source_span, terms


def ordered_names(entities):
    return list(dict.fromkeys(name for _,_,name in sorted(entities)))


def normalized_words_grounded(text):
    clusters=[]
    for i,char in enumerate(text):
        if unicodedata.combining(char) and clusters:
            a,_,old=clusters.pop()
            clusters.append((a,i+1,old+char))
        else:
            clusters.append((i,i+1,char))
    normalized=[]
    indices=[]
    for a,b,sub in clusters:
        clip=unicodedata.normalize('NFKC',sub).casefold()
        normalized.append(clip)
        indices.extend([(a,b)]*len(clip))
    merged=''.join(normalized)
    spans=[]
    for m in re.finditer(r'\w+',merged):
        spans.append((m.group(),indices[m.start()][0],indices[m.end()-1][1]))
    return spans


def overlapping_tokens(offsets,spans):
    return {i for i,(p,q) in enumerate(offsets) if p<q and any(p<b and a<q for a,b in spans)}


def intervals(center, width, native_len):
    a,b=center
    if a<width or b+width>native_len:
        return None
    return (a-width,a),(b,b+width)


def board(width, prefix_n, article_n, center, cue, sham, protected, mask_width):
    require(0<=prefix_n<prefix_n+article_n<width,'Prefix, article and response locations overlap')
    old=intervals(center,mask_width,article_n)
    require(old is not None and set(old)=={cue,sham},'Mask supports lack exact reflection around the answer mention')
    proposals={
      'full':(),
      'cue_masked':tuple(range(prefix_n+cue[0],prefix_n+cue[1])),
      'sham_masked':tuple(range(prefix_n+sham[0],prefix_n+sham[1])),
    }
    a,b=map(set,(proposals['cue_masked'],proposals['sham_masked']))
    fixed=set(range(prefix_n+center[0],prefix_n+center[1]))|{prefix_n+k for k in protected}
    require(len(a)==len(b)==mask_width and len(a^b)==2*mask_width and not (a|b)&fixed and
       not (a|b)&set(range(prefix_n+article_n,width)), 'Cue and sham cardinality or protected coordinates changed')
    # Independent nuisance tag for full no-op. Tokens and mask remain literally unchanged.
    proposals['full_noop']=tuple(proposals['full'])
    return proposals


def suffix_gap(width,boundary,delta):
    require(0<boundary<width and type(delta) is int and delta>0,'Wrong fixed geometry of gap sensitivity')
    original=tuple(range(width))
    gapped=tuple(i+(delta if i>=boundary else 0) for i in original)
    require(all(a<b for a,b in zip(gapped,gapped[1:])) and gapped[:boundary]==original[:boundary] and
            all(b-a==delta for a,b in zip(original[boundary:],gapped[boundary:])),
            'Position IDs failed constant-suffix or fixed-carrier check')
    return original,gapped


def carrier(article, query, choices, answer, tok, spec):
    pre='Read the article and complete the query with one entity from the list.\n\nArticle:\n\n'
    tail=' \n\nQuery: '+query+'\nCandidates: '+json.dumps(choices,ensure_ascii=False,separators=(', ',': '))+'\nAnswer:'
    enc=lambda x:tok.encode(x,add_special_tokens=False).ids
    full=pre+article.text+tail
    p,t=enc(pre),enc(tail)
    blocked_answer=enc(' '+answer)
    expected=p+article.ids+t
    if len(blocked_answer)>spec['max_answer_tokens'] or len(expected)+len(blocked_answer)>spec['max_prompt_with_answer']:
        return 'complete_prompt_budget',None
    if not blocked_answer or article.decode(article.ids)!=article.text or article.decode(expected)!=full or enc(full)!=expected or enc(full+' '+answer)!=expected+blocked_answer:
        return 'exact_native_full_prompt_roundtrip',None
    return 'admitted',{'prompt':full,'token_ids':expected,'article_token_offset':len(p),'answer_ids':blocked_answer}


def materialize(row,q,tok,spec):
    try:
        gold,_,_=exact_query_targets(row,q)
        entities={source_span(row['passage']['text'],v) for v in row['passage']['entities']}
    except (ValueError,TypeError,KeyError):
        return 'strict_native_answer_or_candidate',None
    article=Article(row['passage']['text'],tok)
    candidates=ordered_names(entities)
    enc=tok.encode(article.text,add_special_tokens=False)
    require(enc.ids==article.ids,'Single pinned tokenizer re-encoded different original passage')
    words=normalized_words_grounded(article.text)
    alias=terms(gold[0][2])
    occurrences=lexical_occurrences([x[0] for x in words],alias)
    char_spans={(a,b) for a,b,_ in entities}
    char_spans.update((words[k][1],words[k+len(alias)-1][2]) for k in occurrences)
    char_spans.update((m.start(),m.end()) for m in re.finditer(r'@highlight',article.text))
    protected=overlapping_tokens(enc.offsets,char_spans)
    qterms=set(terms(q['query']))-set(spec['fixed_stopwords'])
    centers=[]
    seen={'native':False,'geometry':False,'protected':False,'salience':False,'frame':False,'budget':False}
    for y in gold:
        center=article.target(y)
        if center is None:
            continue
        seen['native']=True
        edges=intervals(center,spec['mask_width'],len(article.ids))
        if not edges:
            continue
        aa,bb=edges
        left,right=map(article.literal,edges)
        if left is None or right is None:
            continue
        seen['geometry']=True
        if any(set(range(a,b))&protected for a,b in edges):
            continue
        seen['protected']=True
        lwork=len(set(terms(left))&qterms)
        rwork=len(set(terms(right))&qterms)
        if lwork==rwork:
            continue
        seen['salience']=True
        cue,sham=(aa,bb) if lwork>rwork else (bb,aa)
        primary,control=max(lwork,rwork),min(lwork,rwork)
        result,frame=carrier(article,q['query'],candidates,y[2],tok,spec)
        seen['budget']|=(result=='complete_prompt_budget')
        if frame is None:
            continue
        seen['frame']=True
        offset=frame['article_token_offset']
        width=len(frame['token_ids'])
        masks=board(width,offset,len(article.ids),center,cue,sham,protected,spec['mask_width'])
        suffix_gap(width+len(frame['answer_ids']),offset+len(article.ids),spec['secondary_suffix_gap'])
        snippets={}
        for key,span in (('cue_masked',cue),('sham_masked',sham)):
            a,b=article.boundaries[span[0]],article.boundaries[span[1]]
            require(article.text[a:b]==article.literal(span),'Human mask coordinates changed scientific meaning')
            snippets[key]=[a,b]
        identity=digest_key(spec['center_salt'],[row['idx'],q['idx'],*center])
        centers.append(((-primary+control,-primary,identity),{
            'prompt':frame['prompt'],'query':q['query'],'candidate_inventory':candidates,
            'answer':y[2],'article':article.text,'article_token_offset':offset,'article_tokens':len(article.ids),
            'physical_prompt_tokens':width,'physical_answer_tokens':len(frame['answer_ids']),
            'mention_positions':[offset+i for i in range(*center)],'mask_positions':masks,
            'masked_article_character_ranges':snippets,'support_overlap':primary,'sham_overlap':control,
            'visible_whitespace_collateral':sum(c.isspace() for c in article.text[y[0]:y[1]]),
            'prompt_token_sha256':sha256(json.dumps(frame['token_ids'],separators=(',',':')).encode()).hexdigest(),
            'left_cue':cue[0]<center[0]}))
    if centers:
        centers.sort(key=lambda k:k[0])
        return 'admitted',centers[0][1]
    for gate,outcome in (('native','exact_native_gold_subwords'),('geometry','reflection_or_contiguous_word_boundary'),
                         ('protected','protected_candidate_or_alias_conflict'),('salience','no_strict_visible_lexical_orientation')):
        if not seen[gate]:
            return outcome,None
    return ('complete_prompt_budget' if seen['budget'] else 'exact_native_full_prompt_roundtrip'),None
