"""Count-only functions for author MASH-QA geometry. This module has no data ingress CLI."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import re
import unicodedata

PUBLISHED = {"train":27728,"development":3493,"test":3587}
MIN_TEST = 80
PAIR_SALT = "kam-e443-mashqa-pair-v1"
WORD = re.compile(r"[^\W_]+",re.UNICODE)
MAX_CANDIDATE_COMPARISONS = 5_000_000


def need(test,code):
    if not test:
        raise ValueError(code)


def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"),sort_keys=True).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def normalized_article(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def shingle(text,n):
    tokens=WORD.findall(normalized_article(text))
    return frozenset(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def spans(value,width,*,ordered):
    need(type(value) is list and value,"nonempty_offset_structure")
    result=[]
    for pair in value:
        need(type(pair) is list and len(pair)==2 and all(type(x) is int for x in pair),"typed_start_and_length")
        lo,length=pair
        need(0<=lo and 0<length and lo+length<=width,"outside_context_offset")
        result.append((lo,length))
    need(len(result)==len(set(result)),"ambiguous_repeated_coordinate")
    if ordered:
        need(all(l+l_end<=r for (l,l_end),(r,_) in zip(result[:-1],result[1:],strict=True)),
             "nonoverlapping_original_sentence_order")
    return tuple(result)


def row_labels(qa,context,inventory):
    need(type(qa.get("is_impossible")) is bool,"native_answerability_type")
    if qa["is_impossible"]:
        return None,"native_impossible",None
    if inventory is None:
        return None,"invalid_sentence_inventory",None
    ans=qa.get("answers")
    need(type(ans) is list and len(ans)==1 and type(ans[0]) is dict,"ambiguous_answer_count")
    row=ans[0]
    need("answer_start" in row and type(row.get("text")) is str and bool(row["text"].strip()),"native_answer_text_or_start")
    gold=spans(row.get("answer_starts"),len(context),ordered=False)
    need(set(gold)<=set(inventory),"gold_not_an_exact_author_sentence")
    order=tuple(i for i,span in enumerate(inventory) if span in gold)
    pieces=[context[lo:lo+n] for lo,n in gold]
    if row["text"] in ("".join(pieces)," ".join(pieces)):
        lit="literal_join"
    elif normalized_article(row["text"])==normalized_article(" ".join(pieces)):
        lit="normalized_join"
    else:
        lit="different_from_mapped_join"
    return frozenset(order),"mapped_answer",lit


@dataclass(frozen=True)
class Question:
    source_id: tuple
    normalized: str
    gold: frozenset | None
    status: str
    literal: str | None


@dataclass(frozen=True)
class Document:
    role: str
    entry: int
    article: str | None
    context: str
    coordinates: tuple | None
    sentences: tuple
    q: tuple


def parse_role(role, payload, article_binding):
    need(role in PUBLISHED and type(payload) is dict and type(payload.get("data")) is list,"unknown_role_or_root_schema")
    docs=[]
    for index,entry in enumerate(payload["data"]):
        need(type(entry) is dict and type(entry.get("paragraphs")) is list and bool(entry["paragraphs"]),"author_entry_shape")
        article=article_binding.get((role,index))
        need(article is None or (type(article) is str and 0<len(article)<=512),"unclear_attested_article_identity")
        for p in entry["paragraphs"]:
            need(type(p) is dict and type(p.get("context")) is str and bool(p["context"].strip())
                 and type(p.get("qas")) is list,"author_context_shape")
            context=p["context"]
            try:
                coordinate=spans(p.get("sent_starts"),len(context),ordered=True)
                sentences=tuple(context[lo:lo+n] for lo,n in coordinate)
                need(all(s.strip() for s in sentences),"blank_candidate_sentence")
            except ValueError:
                coordinate=None
                sentences=()
            parsed=[]
            for row in p["qas"]:
                need(type(row) is dict and type(row.get("id")) in (int,str),"author_question_identity")
                txt=row.get("question")
                need(type(txt) is str and bool(txt.strip()),"author_question_wording")
                raw_id=row["id"]
                need(not isinstance(raw_id,str) or bool(raw_id.strip()),"blank_author_question_id")
                try:
                    gold,status,lit=row_labels(row,context,coordinate)
                except ValueError as err:
                    gold,status,lit=None,str(err),None
                parsed.append(Question((type(raw_id).__name__,raw_id),normalized_article(txt),gold,status,lit))
            docs.append(Document(role,index,article,context,coordinate,sentences,tuple(parsed)))
    return docs


class Components:
    def __init__(self,n):
        self.roots=list(range(n))
        self.depth=[0]*n

    def find(self,i):
        while i!=self.roots[i]:
            self.roots[i]=self.roots[self.roots[i]]
            i=self.roots[i]
        return i

    def connect(self,i,j):
        a,b=self.find(i),self.find(j)
        if a==b:
            return
        if self.depth[a]<self.depth[b]:
            a,b=b,a
        self.roots[b]=a
        self.depth[a]+=int(self.depth[a]==self.depth[b])


def near_pairs(values, p, q, *, max_checks=MAX_CANDIDATE_COMPARISONS):
    """Exact Jaccard via complete common-prefix candidates plus exact set unions."""
    freq=Counter(word for value in values for word in value)
    index=defaultdict(list)
    checks=0
    for j,v in enumerate(values):
        if not v:
            continue
        size=len(v)
        keep=size-(p*size+q-1)//q+1
        prefix=sorted(v,key=lambda w:(freq[w],w))[:keep]
        possible={i for w in prefix for i in index[w] if min(size,len(values[i]))*q>=p*max(size,len(values[i]))}
        checks+=len(possible)
        need(checks<=max_checks,"strict_near_duplicate_exact_comparison_budget")
        for i in sorted(possible):
            u=values[i]
            if q*len(u&v)>=p*len(u|v):
                yield i,j
        for w in prefix:
            index[w].append(j)


def graph(docs):
    groups=Components(len(docs))
    prior={}
    question_ngram=[]
    q_doc=[]
    for i,doc in enumerate(docs):
        keys=[("entry",doc.role,doc.entry),("article_normalized",normalized_article(doc.context))]
        if doc.article is not None:
            keys.append(("article_id",doc.article))
        for item in doc.q:
            keys.extend((("question_id",item.source_id),("question_normalized",item.normalized)))
            norm3=shingle(item.normalized,3)
            if len(norm3)>=4:
                question_ngram.append(norm3)
                q_doc.append(i)
        for k in keys:
            groups.connect(i,prior.setdefault(k,i))
    counts={"near_article_pairs":0,"near_question_pairs":0}
    for i,j in near_pairs([shingle(d.context,5) for d in docs],4,5):
        groups.connect(i,j)
        counts["near_article_pairs"]+=1
    for i,j in near_pairs(question_ngram,9,10):
        groups.connect(q_doc[i],q_doc[j])
        counts["near_question_pairs"]+=1
    return groups,counts


def select_pair(role,ctx,coords,slices,questions):
    by_question=defaultdict(list)
    by_id=defaultdict(set)
    for q in questions:
        by_id[q.source_id].add((q.normalized,q.gold))
    ambiguous_ids={ident for ident,variants in by_id.items() if len(variants)>1}
    for q in questions:
        if q.gold is not None and q.source_id not in ambiguous_ids:
            by_question[q.normalized].append(q)
    eligible=[]
    duplicate_labels=0
    for qlist in by_question.values():
        if len({q.gold for q in qlist})!=1:
            duplicate_labels+=len(qlist)
            continue
        eligible.append(min(qlist,key=lambda q:digest(q.source_id)))
    values=tuple(normalized_article(s) for s in slices)
    article_inventory_sha=digest((ctx,coords))
    stats=Counter()
    winner=None
    for a,b in combinations(eligible,2):
        ax,bx=a.gold-b.gold,b.gold-a.gold
        union=a.gold|b.gold
        if not ax or not bx:
            stats["no_both_exclusive_sets"]+=1
        elif len(slices)<6 or len(slices)-len(union)<2:
            stats["insufficient_background"]+=1
        elif max(len(a.gold),len(b.gold))<2:
            stats["both_single_sentence"]+=1
        elif {values[i] for i in ax}&{values[i] for i in bx}:
            stats["opposing_identical_sentence"]+=1
        else:
            qids=sorted((a.source_id,b.source_id),key=digest)
            word=digest((PAIR_SALT,role,article_inventory_sha,qids))
            n=min(len(a.gold),len(b.gold))
            rec=(word,len(union),int(n>=2))
            if winner is None or rec<winner:
                winner=rec
            stats["strict_pairs"]+=1
    stats["ambiguous_duplicate_question_rows"]=duplicate_labels+sum(q.source_id in ambiguous_ids for q in questions)
    return winner,stats


def qualify(payloads, article_binding, prior_norm_digests, expected=PUBLISHED):
    need(set(payloads)==set(PUBLISHED)==set(expected),"three_exact_publisher_roles_required")
    need(all(k[0] in PUBLISHED and type(k[1]) is int and 0<=k[1]<len(payloads[k[0]]["data"])
             for k in article_binding),"extra_owner_article_binding")
    docs=[]
    counters={r:Counter() for r in PUBLISHED}
    for role in PUBLISHED:
        now=parse_role(role,payloads[role],article_binding)
        c=counters[role]
        c["raw_questions"]=sum(len(d.q) for d in now)
        need(c["raw_questions"]==expected[role],"published_question_count_differs")
        for d in now:
            c["original_contexts"]+=1
            c["attested_contexts"]+=d.article is not None
            c["invalid_original_candidate_inventories"]+=d.coordinates is None
            for row in d.q:
                c[row.status]+=1
                if row.literal is not None:
                    c[row.literal]+=1
        docs.extend(now)
    comps,near=graph(docs)
    all_components=defaultdict(list)
    for i,d in enumerate(docs):
        all_components[comps.find(i)].append(d)
    test_twin,test_attested=0,0
    clean_unions=Counter()
    for component in all_components.values():
        roles={d.role for d in component}
        for role in roles:
            counters[role]["global_components"]+=1
            counters[role]["cross_role_components"]+=len(roles)>1
        older=any(digest(["article",normalized_article(d.context)]) in prior_norm_digests
                  or any(digest(["question",q.normalized]) in prior_norm_digests for q in d.q) for d in component)
        by_coord=defaultdict(list)
        for d in component:
            if d.coordinates is not None:
                key=(d.role,d.article,d.context,d.coordinates,d.sentences)
                by_coord[key].extend(d.q)
        eligible=defaultdict(list)
        for (role,article,ctx,coords,slices),qs in by_coord.items():
            optimum,metrics=select_pair(role,ctx,coords,slices,qs)
            counters[role].update(metrics)
            if optimum is not None:
                eligible[role].append((optimum,article))
        for role,choices in eligible.items():
            counters[role]["strict_components_before_reservations"]+=1
            counters[role]["strict_components_linking_prior"]+=older
        if roles=={"test"} and not older and eligible["test"]:
            test_twin+=1
            attested=[r for r,a in eligible["test"] if a is not None]
            if attested:
                test_attested+=1
                _,budget,both=min(attested)
                clean_unions[f"support_union_{budget}"]+=1
                clean_unions["both_multi_sentence"]+=both
                clean_unions["union_fits_at_3"]+=budget<=3
                clean_unions["union_fits_at_5"]+=budget<=5
    return {"study":"kam-mashqa-e443-source-count-v1","official_articles_confirmatory_gate":test_attested>=MIN_TEST,
            "minimum_attested_clean_test_twins":MIN_TEST,"test_context_components_clean":test_twin,
            "test_article_attested_components_clean":test_attested,"test_clean_attested_widths":dict(clean_unions),
            "all_component_count":len(all_components),"native_rows_or_ids_exported":0,
            "judged_semantic_support":False,"model_scoring_executed":False,"near_duplicate_census":near,
            "per_role":{r:dict(c) for r,c in counters.items()}}
