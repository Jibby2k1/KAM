#!/usr/bin/env python3
"""Audit pinned TEMPO data and compare timestamp-aware lexical query views."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html import unescape
import json
from math import log, log2
from pathlib import Path
import re
import sqlite3
from time import perf_counter
import unicodedata

import numpy as np
import pyarrow.parquet as pq

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json


REVISION = "1dba7027d0afa628993c6dd794e9b68c657a6fac"
PROTOCOL = "kam-tempo-lexical-temporal-views-v1"
EXPECTED = {
    "history": (801,356493,("56495c2b56866d44ba19eea5a9756c8216e3bd52d65949fadc3e3d17c87ffeb5",
        "f68db11095c9933a8162baafdb517c1d30f14edbe04db49f09ada73bfca6a0f4",
        "a4b22ce7a0609ca3defc14a36ce7a741cbab5ef2f2325568e483f3ee2c198cbb")),
    "hsm": (150,213818,("25f6c18188b88ac4f5dcb58c83b37ac62d1b73b7a2c5fb46d1235019c128f3f0",
        "2703dfade1ba431623405605b64736156209f1297538f8659d33e913246c3d3d",
        "880c5ad095273c86b5d24833185c08ccee3915c16f4f3749348d5771f6f4bd1d")),
    "travel": (100,177677,("d42f60421dac02b374390ccbf3348a3c6473476d6ccf24973a1c6a3ce6ee7b95",
        "be2c5fa463b87b59e00421c25976bb6ea13e2ba7b7d7d29cebca0bbe53401138",
        "666aa368a7ca42c879cc5a153431d3b9f8ec1452d8d00325cb9e8ed10f918025")),
}
CLUSTERED = ("full-corpus","publisher-filter")
METHODS = ("whole","paragraph","year","publisher-plan")
FILES = ("examples","steps","documents")
FETCH = 40
YEAR = re.compile(r"(?:1\d{3}|20\d{2})")
WORD = re.compile(r"[a-z0-9]+")
TAG = re.compile(r"<[/!]?[A-Za-z][^<>]{0,148}>")
LINK = re.compile(r"https?://[^\s)>]+")
STOP = frozenset("""a about after all an and any are as at be been before being both but by can could did do does
for from had has have how i if in into is it its me most my no not of on one or other our so some than that
the their them then there these they this through time to too up us use very was were what when where which
while who will with without would you your http www com html pdf""".split())


def source_paths(root,domain):
    return {k:root/k/f"{domain}.parquet" for k in FILES}


def verify_file(path,expected_size,expected_digest):
    assert digest(path)==expected_digest,path
    result = pq.ParquetFile(path)
    assert result.metadata.num_rows==expected_size
    return result


def index(root,domain):
    source = source_paths(root,domain)["documents"]
    _,count,checks = EXPECTED[domain]
    store = root/f"{domain}.sqlite3"
    guard = root/f"{domain}-index.json"
    if guard.exists() and store.exists():
        reference = json.loads(guard.read_bytes())
        assert reference["source_sha256"]==checks[2] and reference["indexed_documents"]==count
        return
    pending = store.with_suffix(".pending.sqlite3")
    assert not pending.exists(),f"unfinished build at {pending}"
    doc_data = verify_file(source,count,checks[2])
    started = perf_counter()
    db = sqlite3.connect(pending)
    try:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE doc_ids (rowid INTEGER PRIMARY KEY, label TEXT NOT NULL UNIQUE);
            CREATE VIRTUAL TABLE lexical USING fts5(body,content='',tokenize='unicode61 remove_diacritics 2');
            CREATE VIRTUAL TABLE vocabulary USING fts5vocab(lexical,'row');
        """)
        offset = 0
        for batch in doc_data.iter_batches(batch_size=2048,columns=["id","content"]):
            items = batch.to_pylist()
            ids = [(offset+i,row["id"]) for i,row in enumerate(items,1)]
            texts = [(offset+i,row["content"] or "") for i,row in enumerate(items,1)]
            assert all(x.startswith(domain+"/") for _,x in ids)
            db.executemany("INSERT INTO doc_ids(rowid,label) VALUES (?,?)",ids)
            db.executemany("INSERT INTO lexical(rowid,body) VALUES (?,?)",texts)
            offset += len(items)
            db.commit()
        assert offset==count
        db.execute("INSERT INTO lexical(lexical) VALUES('optimize')")
        db.commit()
        assert db.execute("SELECT count(*) FROM doc_ids").fetchone()[0]==count
        assert db.execute("SELECT count(*) FROM lexical").fetchone()[0]==count
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()
    pending.replace(store)
    write_json(guard,{"protocol":PROTOCOL,"source_sha256":checks[2],"indexed_documents":offset,
                      "seconds":perf_counter()-started,"sqlite":sqlite3.sqlite_version})


def surface(text):
    text = TAG.sub(" ",LINK.sub(" ",unescape(text)))
    fold = unicodedata.normalize("NFKD",text.casefold())
    plain = "".join(c for c in fold if not unicodedata.combining(c))
    return [token for token in WORD.findall(plain) if len(token)>1 and token not in STOP]


def views(query):
    terms = surface(query)
    years = list(dict.fromkeys(w for w in terms if YEAR.fullmatch(w)))[:3]
    if len(years)<2:
        return terms,[],[]
    thematic = [w for w in terms[:18] if not YEAR.fullmatch(w)]
    temporal = []
    placebo = []
    for idx,year in enumerate(years):
        j = terms.index(year)
        context = terms[max(0,j-12):j+13]
        temporal.append(([year],thematic+[w for w in context if not YEAR.fullmatch(w)]))
        a = len(terms)*idx//len(years)
        b = len(terms)*(idx+1)//len(years)
        placebo.append(([],thematic+[w for w in terms[a:b] if not YEAR.fullmatch(w)]))
    return terms,placebo,temporal


def evaluate_ranked(order,gold,steps):
    scores={}
    for k in (5,10,20):
        hit=order[:k]
        hit_set=set(hit)
        positions=[i for i,label in enumerate(hit) if label in gold]
        n_discount=sum(1/log2(i+2) for i in range(min(len(gold),k)))
        evidence=sum(1/log2(i+2) for i in positions)
        scores[str(k)]={"ndcg":evidence/n_discount,"all_gold":int(gold<=hit_set),"any_gold":int(bool(gold&hit_set)),
                        "recall":len(positions)/len(gold)}
        if steps:
            scores[str(k)]["step_coverage"]=sum(bool(hit_set&s) for s in steps)/len(steps)
            scores[str(k)]["all_steps"]=int(all(hit_set&s for s in steps))
    return scores


class DomainSearch:
    def __init__(self,path,n_docs):
        self.db=sqlite3.connect(f"file:{path}?mode=ro",uri=True)
        self.n=n_docs
        self.ids=dict(self.db.execute("SELECT rowid,label FROM doc_ids"))
        assert len(self.ids)==n_docs
        self.known=set(self.ids.values())
        self.frequent={}

    def term_expression(self,tokens,forced):
        tf=Counter(tokens)
        missing=[s for s in dict.fromkeys(tokens+forced) if s not in self.frequent]
        for left in range(0,len(missing),512):
            block=missing[left:left+512]
            query=f"SELECT term,doc FROM vocabulary WHERE term IN ({','.join('?' for _ in block)})"
            got=self.db.execute(query,block)
            result=dict(got)
            self.frequent.update({s:result.get(s,0) for s in block})
        scores=[]
        for w,n in tf.items():
            freq=self.frequent[w]
            if 2<=freq<=self.n*.18:
                scores.append((w,log((self.n+1)/(freq+1))*(1+.12*log(n))))
        priority=[w for w,_ in sorted(scores,key=lambda r:(-r[1],r[0]))]
        token_list=list(dict.fromkeys([w for w in forced if self.frequent[w]>0]+priority))[:24]
        return " OR ".join(f'"{w}"' for w in token_list)

    def retrieve(self,terms,forced,exclusions):
        query=self.term_expression(terms,forced)
        if not query:
            return [],[]
        raw=[self.ids[row[0]] for row in self.db.execute(
            "SELECT rowid FROM lexical WHERE lexical MATCH ? ORDER BY rank,rowid LIMIT ?",
            (query,FETCH+len(exclusions)))]
        return raw[:FETCH],[w for w in raw if w not in exclusions][:FETCH]


def rrf(channel):
    total = defaultdict(float)
    for rank in channel:
        for i,item in enumerate(rank,1):
            total[item] += 1/(60+i)
    return sorted(total,key=lambda label:(-total[label],label))[:FETCH]


def run(root,domain):
    qnum,dnum,expected = EXPECTED[domain]
    s=source_paths(root,domain)
    a=verify_file(s["examples"],qnum,expected[0]).read()
    b=verify_file(s["steps"],qnum,expected[1]).read()
    prompts=a.to_pylist()
    steps={r["id"]:r for r in b.to_pylist()}
    assert len({r["id"] for r in prompts})==len(steps)==qnum
    db=DomainSearch(root/f"{domain}.sqlite3",dnum)
    index_meta=json.loads((root/f"{domain}-index.json").read_bytes())
    assert index_meta["source_sha256"]==expected[2] and index_meta["indexed_documents"]==dnum
    new=[]
    missing=0
    for row in sorted(prompts,key=lambda r:r["id"]):
        label=row["id"]
        record=steps[label]
        gold=set(row["gold_ids"])
        unwanted=set(row["negative_ids"])
        assert record["query"]==row["query"] and set(record["gold_ids"])==gold and gold
        assert not (gold&unwanted)
        present=gold&db.known
        missing+=len(gold-present)
        plan=record["query_guidance"]["retrieval_plan"]
        applied=[(p["action"],set(p["gold_ids"])) for p in plan if p["action"] and p["gold_ids"]]
        step_sets=[d for _,d in applied]
        step_visible=all(s and s<=gold for s in step_sets) and len(step_sets)>=2 and set.union(set(),*step_sets)==gold
        if not step_visible:
            step_sets=[]
        before=perf_counter()
        raw,paragraph,temporal=views(row["query"])
        base=db.retrieve(raw,[],unwanted)
        base_seconds=perf_counter()-before
        probes={"whole":[base]}
        clocks={"whole":base_seconds}
        for mode,variants in (("paragraph",paragraph),("year",temporal),
                              ("publisher-plan",[([],surface(txt)) for txt,_ in applied[:4]])):
            before=perf_counter()
            probes[mode]=[base]+[db.retrieve(terms,force,unwanted) for force,terms in variants]
            clocks[mode]=base_seconds+perf_counter()-before
        scores={}
        selected={}
        for m,channels in probes.items():
            before=perf_counter()
            order=[rrf([q[k] for q in channels]) for k in range(2)]
            clocks[m]+=perf_counter()-before
            if m=="whole":
                assert order==list(base)
            selected[m]={k:r for k,r in zip(CLUSTERED,order,strict=True)}
            scores[m]={k:evaluate_ranked(r,gold,step_sets) for k,r in selected[m].items()}
        new.append({"id":label,"gold":sorted(gold),"step_gold":[sorted(x) for x in step_sets],
                    "year_branches":len(temporal),"applied_publisher_steps":len(applied),
                    "gold_present":sorted(present),"unwanted_count":len(unwanted),
                    "ranking":selected,"scores":scores,"per_query_seconds":clocks})
    db.db.close()
    write_json(root/f"tempo-{domain}-lexical.json",{"protocol":PROTOCOL,"revision":REVISION,"domain":domain,
        "source_sha256":dict(zip(FILES,expected,strict=True)),"index":index_meta,"documents":dnum,
        "missing_gold_edges":missing,"records":new,"evaluator_sha256":digest(Path(__file__))})


def summarize(root,output):
    values={}
    parents={}
    rng=np.random.default_rng(244813)
    for domain,(qnum,dnum,_) in EXPECTED.items():
        file=root/f"tempo-{domain}-lexical.json"
        data=json.loads(file.read_bytes())
        parents[file.stem]=digest(file)
        rows=data["records"]
        assert (data["protocol"],data["domain"],len(rows),data["documents"])==(PROTOCOL,domain,qnum,dnum)
        result={"documents":dnum,"queries":qnum,"missing_gold_edges":data["missing_gold_edges"],
                "any_corpus_gold":sum(bool(r["gold_present"]) for r in rows),"year":sum(r["year_branches"]>0 for r in rows),
                "assigned_multiple_steps":sum(bool(r["step_gold"]) for r in rows),"cells":{}}
        for variant,active in (("all",rows),("multiple_years",[r for r in rows if r["year_branches"]]),
                              ("assigned_steps",[r for r in rows if r["step_gold"]]),
                              ("years_and_steps",[r for r in rows if r["year_branches"] and r["step_gold"]])):
            if not active:
                continue
            result["cells"][variant]={}
            n=len(active)
            draws=rng.integers(n,size=(10000,n))
            for regime in CLUSTERED:
                result["cells"][variant][regime]={}
                for mode in METHODS:
                    stats={}
                    for measure in tuple(active[0]["scores"][mode][regime]["10"]):
                        raw=[r["scores"][mode][regime]["10"].get(measure) for r in active]
                        if any(m is None for m in raw):
                            continue
                        outcome=np.asarray(raw)
                        base_mode="paragraph" if mode=="year" else "whole"
                        ref=np.asarray([r["scores"][base_mode][regime]["10"][measure] for r in active])
                        d=(outcome-ref)[draws].mean(axis=1)
                        stats[measure]={"mean":float(outcome.mean()),"contrast_vs":base_mode,
                            "delta_vs_reference":float((outcome-ref).mean()),"paired95":np.quantile(d,[.025,.975]).tolist()}
                    result["cells"][variant][regime][mode]={"queries":n,"metrics_at_10":stats,
                        "median_local_ms":float(1000*np.median([r["per_query_seconds"][mode] for r in active]))}
        values[domain]=result
    adoption={}
    for domain,result in values.items():
        cohort=result["cells"].get("years_and_steps",{}).get("full-corpus",{}).get("year")
        if cohort is None or cohort["queries"]<40:
            adoption[domain]="under-40"
            continue
        scores=cohort["metrics_at_10"]
        advance=(scores["all_steps"]["delta_vs_reference"]>=.03 and scores["all_steps"]["paired95"][0]>0
                 and scores["ndcg"]["paired95"][0]>=-.015)
        adoption[domain]="pass" if advance else "missed"
    write_json(output,{"protocol":PROTOCOL,"revision":REVISION,"raw_sha256":parents,
                       "source_sha256":digest(Path(__file__)),"domains":values,"predeclared_advance":adoption})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for mode in ("index","run","summary"):
        stage=sub.add_parser(mode)
        stage.add_argument("root",type=Path)
        if mode=="summary":
            stage.add_argument("output",type=Path)
        else:
            stage.add_argument("domain",choices=tuple(EXPECTED))
    args=cli.parse_args()
    if args.stage=="index":
        index(args.root,args.domain)
    elif args.stage=="run":
        run(args.root,args.domain)
    else:
        summarize(args.root,args.output)
