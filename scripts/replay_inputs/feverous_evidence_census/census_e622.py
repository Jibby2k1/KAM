"""Validation-only structural evidence census for the pinned author challenges edition."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import unicodedata

SOURCE_SIZE=18_058_238
SOURCE_ETAG='"d20b556f5fcd546213fc6bf2b936a1c7-2"'
LAST_MODIFIED="Thu, 24 Feb 2022 19:34:58 GMT"
SOURCE_URL="https://fever.ai/download/feverous/feverous_dev_challenges.jsonl"
OWN={"PROSPECTIVE_E622.md","README.md","census_e622.py","fetch_e622.py","fixture_e622.py","generated.safe.json"}
HERE=Path(__file__).resolve().parent
ELEMENT = re.compile(r"^(.+?)_(header_cell|table_caption|sentence|cell|item)_([0-9]{1,8}(?:_[0-9]{1,8}){0,3})$")
LABELS = {"SUPPORTS", "REFUTES"}


def need(condition, reason):
    if not condition:
        raise ValueError("e622-"+reason)


def digest(data):
    return sha256(data).hexdigest()


def from_json(raw):
    def unique(pairs):
        d=dict(pairs)
        need(len(d)==len(pairs),"unambiguous-json-keys")
        return d
    return json.loads(raw,object_pairs_hook=unique,
                      parse_constant=lambda _: need(False,"no-nonfinite-json"))


def stage(pin):
    note=HERE/"E622_STAGE.sha256"
    raw=note.read_bytes()
    need(0<len(raw)<=8192 and digest(raw)==pin,"registered-source")
    seen=set()
    for row in raw.decode("ascii").splitlines():
        stamp,name=row.split("  ",1)
        p=HERE/name
        need(name in OWN-seen and p.resolve(strict=True)==p and p.stat().st_size<=65536
             and digest(p.read_bytes())==stamp,"registered-stage-member")
        seen.add(name)
    need(seen==OWN,"complete-registered-stage")


def canon(text):
    b=unicodedata.normalize("NFKC",text).casefold()
    return " ".join(re.findall(r"[^\W_]+",b))


def decode_element(value):
    if not isinstance(value,str) or not 0<len(value)<=1024:
        return None
    m=ELEMENT.fullmatch(value)
    if not m:
        return None
    p,kind,number=m.groups()
    p=unicodedata.normalize("NFC",p)
    return p,(kind,tuple(map(int,number.split("_"))))


def disjoint_pair(a,b,t,every):
    """Compare two real annotated alternatives and optionally remove all rival positives."""
    a_choices,a_all,_=a
    b_choices,b_all,_=b
    return any(len(l - (b_all if every else r))>=t and len(r - (a_all if every else l))>=t
               for l in a_choices for r in b_choices)


def qualify(data):
    counts=Counter()
    records={}
    duplicate=set()
    for index,raw in enumerate(data.splitlines()):
        if not raw.strip():
            counts["blank_lines"]+=1
            continue
        need(len(raw)<=512*1024,"bounded-validation-row")
        row=from_json(raw)
        if index==0 and isinstance(row,dict) and not any(row.values()):
            counts["original_empty_header"]+=1
            continue
        need(type(row) is dict and type(row.get("id")) is int and row["id"] not in records,
             "unique-development-ids")
        name=canon(row["claim"]) if isinstance(row.get("claim"),str) else ""
        if not name:
            counts["empty_claim_identity"]+=1
        records[row["id"]]=(name,{},{},0)
        if row.get("label") not in LABELS or not name:
            counts["no_positive_verdict_evidence"]+=1
            continue
        alternatives=row.get("evidence")
        if not isinstance(alternatives,list) or not 0<len(alternatives)<=3:
            counts["bad_evidence_alternative_roster"]+=1
            continue
        options,all_positive=defaultdict(set),defaultdict(set)
        complete_sizes=[]
        for group in alternatives:
            elements=group.get("content") if isinstance(group,dict) else None
            if not isinstance(elements,list) or not 0<len(elements)<=128:
                counts["bad_recorded_alternative"]+=1
                continue
            decoded=[decode_element(s) for s in elements]
            if any(x is None for x in decoded):
                counts["unresolved_element_in_alternative"]+=1
                continue
            pages=defaultdict(set)
            for page,item in decoded:
                pages[page].add(item)
                counts["kind_"+item[0]]+=1
            complete_sizes.append(sum(map(len,pages.values())))
            for page,items in pages.items():
                all_positive[page].update(items)
            if len(pages)==1:
                page,items=next(iter(pages.items()))
                options[page].add(frozenset(items))
            else:
                counts["multi_page_recorded_alternative"]+=1
        if options:
            counts["claims_with_a_single_page_alternative"]+=1
        records[row["id"]]=(name,options,all_positive,min(complete_sizes,default=0))
    identities=Counter(name for name,*_ in records.values() if name)
    by_page=defaultdict(list)
    aliases=defaultdict(set)
    for _,(name,options,all_roster,minimum) in records.items():
        if not name or identities[name]!=1:
            if name:
                duplicate.add(name)
            continue
        for p, opts in options.items():
            aliases[canon(p)].add(p)
            by_page[p].append((opts,all_roster[p],minimum))
    groups=defaultdict(set)
    sensitivity=defaultdict(set)
    for page, rows in by_page.items():
        if len(rows)<2:
            continue
        norm=canon(page)
        if not norm:
            continue
        counts["page_names_with_multiple_unique_claims"]+=1
        for a,b in combinations(rows,2):
            for every,lane in ((False,"selected_alternative"),(True,"all_known_alternatives")):
                strict=disjoint_pair(a,b,1,every)
                strong=strict and disjoint_pair(a,b,2,every)
                if strict:
                    groups[lane+"_strict"].add(norm)
                if strong:
                    groups[lane+"_strong"].add(norm)
                    if min(a[2],b[2])>=2:
                        sensitivity[lane+"_strong_no_known_singleton"].add(norm)
                sa=({frozenset(x for x in q if x[0]=="sentence") for q in a[0] if all(x[0]=="sentence" for x in q)},
                    a[1],a[2])
                sb=({frozenset(x for x in q if x[0]=="sentence") for q in b[0] if all(x[0]=="sentence" for x in q)},
                    b[1],b[2])
                if strong and disjoint_pair(sa,sb,2,every):
                    sensitivity[lane+"_strong_text_only"].add(norm)
    for lane in ("selected_alternative","all_known_alternatives"):
        groups[lane+"_strong"] |= set()
        groups[lane+"_strict"] |= set()
        sensitivity[lane+"_strong_no_known_singleton"] |= set()
        sensitivity[lane+"_strong_text_only"] |= set()
        need(groups[lane+"_strong"] <= groups[lane+"_strict"],"nested-page-opportunities")
    need(groups["all_known_alternatives_strong"] <= groups["selected_alternative_strong"],
         "conservative-alternative-upper-nested")
    return {"original_validation_records":len(records),"excluded_duplicate_claim_identities":len(duplicate),
            "normalized_title_groups_with_multiple_literal_titles":sum(len(x)>1 for x in aliases.values()),
            "element_and_row_dispositions":dict(counts),
            "page_component_upper":{k:len(v) for k,v in groups.items()},
            "strong_subclasses_upper":{k:len(v) for k,v in sensitivity.items()}}


def read(path,n,private=True):
    need(path.is_absolute() and path.resolve(strict=True)==path,"canonical-local-source-file")
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as s:
        st=os.fstat(s.fileno())
        need(stat.S_ISREG(st.st_mode) and 0<st.st_size<=n and
             (not private or (stat.S_IMODE(st.st_mode)==0o600 and st.st_uid==os.geteuid())), "bounded-local-source-bytes")
        raw=s.read(n+1)
    need(st.st_size==len(raw),"stable-complete-source-file")
    return raw


def write(path, data):
    need(path.is_absolute() and path.parent.resolve(strict=True)==path.parent
         and path.parent.is_dir() and not path.parent.stat().st_mode&0o077,"canonical-owner-output")
    with os.fdopen(os.open(path,os.O_EXCL|os.O_CREAT|os.O_WRONLY|os.O_NOFOLLOW,0o600),"wb") as out:
        out.write(data)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--transport-sha256",required=True)
    for name in ("input","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    try:
        stage(a.stage_sha256)
        receipt=read(a.input/"transport.safe.json",4096)
        need(digest(receipt)==a.transport_sha256,"independent-transport-receipt")
        x=from_json(receipt)
        corpus=read(a.input/"validation.private.jsonl",SOURCE_SIZE)
        need(x=={"stage_sha256":a.stage_sha256,"source_url":SOURCE_URL,"role":"original-validation",
                 "etag":SOURCE_ETAG,"last_modified":LAST_MODIFIED,"bytes":SOURCE_SIZE,"body_sha256":digest(corpus)}
             and len(corpus)==SOURCE_SIZE,"exact-origin-validation-custody")
        result=qualify(corpus)
        bound=result["page_component_upper"]
        ok=bound["selected_alternative_strict"]>=40 and bound["selected_alternative_strong"]>=12
        safe={"stage_sha256":a.stage_sha256,"transport_sha256":a.transport_sha256,
              "study":"kam-e622-feverous-validation-only-v1","source":x,"minimum_strict_strong":[40,12],
              "validation_geometry_potential_pass":ok,"train_test_or_page_content_opened":False,
              "no_model_fit_scoring_or_source_rows_emitted":True,"result":result}
        data=(json.dumps(safe,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode("utf-8")
        write(a.output,data)
        print(digest(data))
    except (ValueError,KeyError,OSError,TypeError) as err:
        text=str(err)
        raise SystemExit(text if re.fullmatch(r"e622-[a-z0-9-]+",text) else "e622-validation-census-stop") from None


if __name__=="__main__":
    main()
