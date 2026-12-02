"""Source-only E238 tokenizer controls and four exact matched renderings."""
from bisect import bisect_left,bisect_right
from collections import Counter
from functools import cached_property
import json
from source_geometry import digest_key, exact_query_targets, lexical_occurrences, crossed_panels, require, terms


def word(char):
    return char.isalnum() or char=='_'


def disjoint(a,b):
    return a[1]<=b[0] or b[1]<=a[0]


def overlap_free(candidate, blocked):
    return all(disjoint(candidate,b) for b in blocked)


class Article:
    def __init__(self,text,tok):
        self.text=text
        self.tok=tok
        self.ids=tok.encode(text,add_special_tokens=False).ids

    def decode(self,ids):
        return self.tok.decode(ids,skip_special_tokens=False)

    @cached_property
    def boundaries(self):
        if self.decode(self.ids)!=self.text:
            return {}
        found={}
        for i in range(len(self.ids)+1):
            p=self.decode(self.ids[:i])
            if self.text.startswith(p):
                found[i]=len(p)
        return found

    @cached_property
    def character_tokens(self):
        return sorted((c,i) for i,c in self.boundaries.items())

    def at_word_boundary(self,count):
        return count==0 or count==len(self.text) or not (word(self.text[count-1]) and word(self.text[count]))

    def literal(self,span):
        a,b=span
        if not (0<=a<b<=len(self.ids) and a in self.boundaries and b in self.boundaries):
            return None
        l,r=self.boundaries[a],self.boundaries[b]
        if not (l<r and self.at_word_boundary(l) and self.at_word_boundary(r)):
            return None
        out=self.text[l:r]
        if not out.strip() or '@highlight' in out or self.decode(self.ids[a:b])!=out:
            return None
        return out

    def target(self,span):
        l,r,name=span
        starts=self.character_tokens
        if not starts:
            return None
        li=bisect_right(starts,(l,len(self.ids)))-1
        ri=bisect_left(starts,(r,0))
        if li<0 or ri>=len(starts):
            return None
        a,i=starts[li]
        b,j=starts[ri]
        if i>=j or self.text[a:l].strip() or self.text[r:b].strip():
            return None
        if self.decode(self.ids[i:j]).strip()!=name:
            return None
        return i,j

    def spans(self,width,name):
        pool=[]
        for a in range(max(0,len(self.ids)-width+1)):
            span=a,a+width
            fragment=self.literal(span)
            if fragment is None or lexical_occurrences(terms(fragment),name):
                continue
            pool.append(span)
        return pool


def prompts(article, spans, ids, query, choices, stop, spec):
    w,s,c,f0,f1,f2=spans
    cue,sham,carrier=(article.ids[a:b] for a,b in (w,s,c))
    fragments=[article.ids[a:b] for a,b in (f0,f1,f2)]
    sep=article.tok.encode('\n\n',add_special_tokens=False).ids
    frame=fragments[0]+sep+carrier+sep+fragments[1]+sep+carrier+sep+fragments[2]
    coeff=(w[1]-w[0]-len(ids))//2
    try:
        views=crossed_panels(frame,cue,sham,carrier,ids,coeff,spec)
    except ValueError:
        return None
    text_views={}
    pre='Read the article and complete the query with one entity from the list.\n\nArticle:\n\n'
    tail='\n\nQuery: '+query+'\nCandidates: '+json.dumps(choices,ensure_ascii=False,separators=(', ',': '))+'\nAnswer:'
    enc=lambda x:article.tok.encode(x,add_special_tokens=False).ids
    prefix,suffix=enc(pre),enc(tail)
    answer=enc(' '+stop)
    if len(prefix)+len(frame)+len(suffix)+len(answer)>spec['total_position_budget'] or not answer:
        return None
    for key,row in views.items():
        body=article.decode(row)
        if len(lexical_occurrences(terms(body),terms(stop)))!=int(key[0]!='noop'):
            return None
        joined=pre+body+tail
        if enc(joined)!=prefix+row+suffix:
            return None
        if enc(joined+' '+stop)!=prefix+row+suffix+answer:
            return None
        text_views['/'.join(key)]=joined
    return text_views


def find_frame(article,w,s,n,name,sep_len,spec):
    far,near=spec['far_slot_offset'],spec['near_slot_offset']
    tail=spec['active_source_tokens']
    lens=(far-sep_len,near-far-n-2*sep_len,tail-near-n-sep_len)
    if min(lens)<=0:
        return
    pair=(w,s)
    by_len={length:[e for e in article.spans(length,name) if overlap_free(e,pair)] for length in set(lens+(n,))}
    for c in by_len[n]:
        blocked=(*pair,c)
        fills=[]
        for width in lens:
            first=next((r for r in by_len[width] if (not fills or r[0]>=fills[-1][1]) and overlap_free(r,blocked)),None)
            if first is None:
                break
            fills.append(first)
        if len(fills)==3:
            yield w,s,c,*fills


def materialize(row,q,tok,spec):
    try:
        gold,shore,choices=exact_query_targets(row,q)
    except (ValueError,TypeError,KeyError):
        return 'strict_native_answer_or_candidate',None
    if len(shore)<2:
        return 'second_literal_candidate_missing',None
    paper=Article(row['passage']['text'],tok)
    sep=tok.encode('\n\n',add_special_tokens=False).ids
    if len(paper.ids)<spec['active_source_tokens']-4*len(sep)+2*min(spec['context_radius_predeclared'])+1:
        return 'inadequate_article_length',None
    verified={span:paper.target(span) for span in shore}
    if len([i for i in verified.values() if i is not None])<2:
        return 'exact_registered_entity_tokens',None
    failures=Counter()
    for radius in spec['context_radius_predeclared']:
        for w in gold:
            if verified[w] is None:
                continue
            i,j=verified[w]
            wid=j-i
            if wid>spec['maximum_gold_subwords']:
                continue
            answer=paper.ids[i:j]
            wl=(i-radius,j+radius)
            if paper.literal(wl) is None:
                continue
            for s in shore:
                if w==s or w[2]!=s[2] or verified[s] is None:
                    continue
                p,t=verified[s]
                if answer!=paper.ids[p:t]:
                    continue
                sl=(p-radius,t+radius)
                if not disjoint(wl,sl) or paper.literal(sl) is None:
                    continue
                failures['matched_loci']+=1
                for chunks in find_frame(paper,wl,sl,len(answer)+2*radius,terms(w[2]),len(sep),spec):
                    failures['equal_frame']+=1
                    texts=prompts(paper,chunks,answer,q['query'],choices,w[2],spec)
                    if texts:
                        return 'admitted',{'query':q['query'],'choices':choices,'texts':texts,
                            'gold_exact':w[2],'radius':radius,'answer_token_count':wid,
                            'cue':paper.literal(wl),'matched_mention':paper.literal(sl),
                            'carrier':paper.literal(chunks[2]),'native_prompt':paper.text,
                            'match_private_sha256':digest_key('e238-valid-source-geometry',texts)}
    if failures['equal_frame']:
        return 'roundtrip_or_answer_shadow_control',None
    if failures['matched_loci']:
        return 'no_disjoint_equal_natural_frame',None
    return 'exact_equal_answer_window_alignment',None
